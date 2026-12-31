//! 3D volumetric scalar field (`ScalarGrid`), trilinear interpolation, gradients, and grid arithmetic.

pub(crate) const BOHR_TO_ANG: f64 = 0.529_177_210_903;
pub(crate) const ANG_TO_BOHR: f64 = 1.0 / BOHR_TO_ANG;
pub(crate) const HARTREE_TO_KCAL: f64 = 627.509_474_063_1;
pub(crate) const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Semantic kind of a volumetric scalar field.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum FieldKind {
    Orbital,
    Density,
    SpinDensity,
    Potential,
    DensityDiff,
    Elf,
    Other,
}

impl FieldKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            FieldKind::Orbital => "Orbital",
            FieldKind::Density => "Density",
            FieldKind::SpinDensity => "Spin Density",
            FieldKind::Potential => "Potential",
            FieldKind::DensityDiff => "Density Diff",
            FieldKind::Elf => "ELF",
            FieldKind::Other => "Scalar Field",
        }
    }

    pub(crate) fn short_tag(self) -> &'static str {
        match self {
            FieldKind::Orbital => "MO",
            FieldKind::Density => "Rho",
            FieldKind::SpinDensity => "Spin",
            FieldKind::Potential => "ESP",
            FieldKind::DensityDiff => "dRho",
            FieldKind::Elf => "ELF",
            FieldKind::Other => "Grid",
        }
    }

    /// Suggested default isovalue in atomic units (or natural field units).
    pub(crate) fn default_iso(self, max_abs: f32) -> f32 {
        let base = match self {
            FieldKind::Orbital => 0.03,
            FieldKind::Density => 0.002,
            FieldKind::SpinDensity => 0.004,
            FieldKind::DensityDiff => 0.002,
            FieldKind::Elf => 0.80,
            FieldKind::Potential => 0.03,
            FieldKind::Other => (max_abs * 0.15).max(1e-4),
        };
        if max_abs > 0.0 && base >= max_abs * 0.95 {
            (max_abs * 0.25).max(1e-5)
        } else {
            base
        }
    }

    /// Quick-select isovalue presets appropriate for this field kind.
    pub(crate) fn iso_presets(self) -> &'static [f32] {
        match self {
            FieldKind::Orbital => &[0.02, 0.03, 0.05, 0.08],
            FieldKind::Density => &[0.0004, 0.001, 0.002, 0.05],
            FieldKind::SpinDensity => &[0.001, 0.002, 0.004, 0.01],
            FieldKind::DensityDiff => &[0.0005, 0.001, 0.002, 0.005],
            FieldKind::Elf => &[0.70, 0.80, 0.85, 0.90],
            FieldKind::Potential => &[0.01, 0.03, 0.05, 0.10],
            FieldKind::Other => &[0.001, 0.01, 0.05, 0.10],
        }
    }

    /// Whether both positive and negative lobes should be shown by default.
    pub(crate) fn default_signed(self, min_val: f32, max_val: f32) -> bool {
        match self {
            FieldKind::Orbital | FieldKind::SpinDensity | FieldKind::DensityDiff | FieldKind::Potential => {
                min_val < -1e-6 && max_val > 1e-6
            }
            FieldKind::Density | FieldKind::Elf => false,
            FieldKind::Other => min_val < -max_val.abs() * 0.05 && max_val > 1e-6,
        }
    }
}

/// Detect field kind from comment/title/filename metadata and data range.
pub(crate) fn detect_field_kind(meta: &str, data: &[f32], has_mo_header: bool) -> FieldKind {
    let lower = meta.to_ascii_lowercase();
    if lower.contains("elf") {
        return FieldKind::Elf;
    }
    if lower.contains("potential") || lower.contains("esp") || lower.contains("epot") || lower.contains("locpot") {
        return FieldKind::Potential;
    }
    if lower.contains("spin") || lower.contains("magnet") {
        return FieldKind::SpinDensity;
    }
    if lower.contains("diff") || lower.contains("delta") || lower.contains("cdd") {
        return FieldKind::DensityDiff;
    }
    if has_mo_header
        || lower.contains("orbital")
        || lower.contains("mo=")
        || lower.contains("mo ")
        || lower.contains(" mo")
        || lower.contains("homo")
        || lower.contains("lumo")
        || lower.contains("nto")
    {
        return FieldKind::Orbital;
    }
    if lower.contains("density") || lower.contains("dens") || lower.contains("rho") || lower.contains("scf") {
        return FieldKind::Density;
    }
    let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
    for &v in data {
        if v.is_finite() {
            if v < mn {
                mn = v;
            }
            if v > mx {
                mx = v;
            }
        }
    }
    if mn >= -1e-3 && mx > 0.0 && mx <= 1.05 {
        FieldKind::Other
    } else if mn >= -1e-5 && mx > 0.0 {
        FieldKind::Density
    } else {
        FieldKind::Other
    }
}

/// Inverse of the 3x3 column matrix `M = [axes[0], axes[1], axes[2]]`.
/// Multiplying `inv * (p - origin)` yields fractional voxel indices `[fx, fy, fz]`.
pub(crate) fn invert_axes(axes: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let a = axes[0];
    let b = axes[1];
    let c = axes[2];
    let c00 = b[1] * c[2] - c[1] * b[2];
    let c01 = -(b[0] * c[2] - c[0] * b[2]);
    let c02 = b[0] * c[1] - c[0] * b[1];

    let c10 = -(a[1] * c[2] - c[1] * a[2]);
    let c11 = a[0] * c[2] - c[0] * a[2];
    let c12 = -(a[0] * c[1] - c[0] * a[1]);

    let c20 = a[1] * b[2] - b[1] * a[2];
    let c21 = -(a[0] * b[2] - b[0] * a[2]);
    let c22 = a[0] * b[1] - b[0] * a[1];

    let det = a[0] * c00 + a[1] * c01 + a[2] * c02;
    if det.abs() < 1e-18 {
        return None;
    }
    let inv_det = 1.0 / det;
    Some([
        [c00 * inv_det, c01 * inv_det, c02 * inv_det],
        [c10 * inv_det, c11 * inv_det, c12 * inv_det],
        [c20 * inv_det, c21 * inv_det, c22 * inv_det],
    ])
}

/// 3D regular (possibly skewed) scalar grid stored in Bohr coordinates, x-outer / z-inner order.
#[derive(Clone, Debug)]
pub(crate) struct ScalarGrid {
    pub(crate) origin: [f64; 3],
    pub(crate) axes: [[f64; 3]; 3],
    pub(crate) dims: [usize; 3],
    pub(crate) data: Vec<f32>,
    pub(crate) kind: FieldKind,
    pub(crate) label: String,
    pub(crate) periodic: bool,
    /// True when values are stored natively in eV (e.g. VASP LOCPOT) rather than atomic units.
    pub(crate) native_ev: bool,
    /// Wavefunction generation that produced this grid (`None` for externally loaded grids).
    pub(crate) wf_gen: Option<u64>,
    pub(crate) min_val: f32,
    pub(crate) max_val: f32,
}

/// Result of automatic field-aware optimal isovalue estimation.
#[derive(Clone, Debug)]
pub(crate) struct IsoSuggestion {
    pub(crate) iso: f32,
    pub(crate) note: String,
}

/// O(N) IEEE-754 float-histogram quantile on `|v|` enclosing `frac` of total weight.
/// Uses the top 15 bits of `|v|: f32` (8-bit exponent + top 7 mantissa bits = 32,768 bins,
/// < 0.78% relative bin width across the full dynamic range, zero sorting or subsampling).
/// - Orbitals (`ψ` in bohr^-3/2): `weight = |a| a * a` (probability density `|ψ|²`).
/// - Density differences (`Δρ`), spin density, or partial densities (`PARCHG`): `weight = |a| a`.
pub(crate) fn iso_for_fraction(
    data: &[f32],
    frac: f64,
    weight: impl Fn(f64) -> f64,
) -> Option<f32> {
    let mut hist = vec![0.0f64; 1 << 15];
    let mut total = 0.0f64;
    for &v in data {
        if !v.is_finite() {
            continue;
        }
        let a = v.abs();
        if a <= 0.0 {
            continue;
        }
        let w = weight(a as f64);
        if w > 0.0 && w.is_finite() {
            let bin = ((a.to_bits() >> 16) as usize).min((1 << 15) - 1);
            hist[bin] += w;
            total += w;
        }
    }
    if total <= 0.0 {
        return None;
    }
    let target = frac.clamp(0.01, 0.999) * total;
    let mut acc = 0.0f64;
    for (i, &w) in hist.iter().enumerate().rev() {
        acc += w;
        if acc >= target {
            return Some(f32::from_bits((i as u32) << 16));
        }
    }
    None
}

/// Estimate signed value percentiles `(p50, p95)` in O(N) using a 4096-bin linear histogram over `[min_val, max_val]`.
fn signed_percentiles_50_95(data: &[f32], min_val: f32, max_val: f32) -> (f32, f32) {
    let span = (max_val - min_val) as f64;
    if !span.is_finite() || span <= 1e-12 {
        return (min_val, max_val);
    }
    const BINS: usize = 4096;
    let mut counts = [0u64; BINS];
    let mut total = 0u64;
    let inv_span = (BINS - 1) as f64 / span;
    for &v in data {
        if v.is_finite() {
            let idx = (((v - min_val) as f64) * inv_span).clamp(0.0, (BINS - 1) as f64) as usize;
            counts[idx] += 1;
            total += 1;
        }
    }
    if total == 0 {
        return (min_val, max_val);
    }
    let q_val = |q: f64| -> f32 {
        let target = (total as f64 * q).ceil() as u64;
        let mut acc = 0u64;
        for (i, &c) in counts.iter().enumerate() {
            acc += c;
            if acc >= target {
                return min_val + ((i as f64 + 0.5) / BINS as f64 * span) as f32;
            }
        }
        max_val
    };
    (q_val(0.50), q_val(0.95))
}

fn fmt_iso_short(v: f32) -> String {
    let a = v.abs();
    if a == 0.0 {
        "0".into()
    } else if a >= 0.1 {
        format!("{a:.3}")
    } else if a >= 0.001 {
        format!("{a:.4}")
    } else {
        format!("{a:.2e}")
    }
}

impl ScalarGrid {
    /// Suggest an optimal isovalue tailored to this scalar field's physical kind, units, and distribution.
    pub(crate) fn suggest_isovalue(&self) -> IsoSuggestion {
        let max_abs = self.max_abs();
        if max_abs <= 1e-12 || self.data.is_empty() {
            return IsoSuggestion {
                iso: self.kind.default_iso(max_abs),
                note: "Empty or zero scalar field".into(),
            };
        }
        let clamp_visible = |v: f32| -> f32 {
            if v > 0.0 && v < max_abs * 0.98 {
                v
            } else {
                (max_abs * 0.25).max(1e-6)
            }
        };
        let lower_lbl = self.label.to_ascii_lowercase();
        let is_parchg = lower_lbl.contains("parchg");

        match self.kind {
            FieldKind::Orbital => {
                if is_parchg {
                    // Partial charge density (already |ψ|², do not square)
                    let iso = clamp_visible(
                        iso_for_fraction(&self.data, 0.80, |a| a)
                            .unwrap_or_else(|| self.kind.default_iso(max_abs)),
                    );
                    IsoSuggestion {
                        iso,
                        note: format!("Suggested PARCHG iso = {} (80% enclosed density)", fmt_iso_short(iso)),
                    }
                } else {
                    // Molecular orbital ψ (bohr^-3/2):
                    // 1) Base contour encloses 80% of |ψ|² (sharper lobe definition than 85% while keeping
                    //    delocalized/multi-center lobes visible).
                    // 2) Diffuse-halo guard prevents large-volume low-amplitude 4πr² mist from pulling
                    //    valence orbital contours down near zero.
                    // 3) Non-periodic boundary-closure floor keeps the suggested contour strictly above
                    //    the grid's outer face amplitude so lobes never slice open against the box walls.
                    let sum_sq: f64 = self
                        .data
                        .iter()
                        .filter(|v| v.is_finite())
                        .map(|&v| {
                            let d = v as f64;
                            d * d
                        })
                        .sum();
                    let norm = sum_sq * self.voxel_volume();
                    let base_iso = clamp_visible(
                        iso_for_fraction(&self.data, 0.85, |a| a * a).unwrap_or(0.03),
                    );
                    let diffuse_floor = (max_abs * 0.065).min(0.022);
                    let mut iso = if diffuse_floor < max_abs * 0.80 {
                        base_iso.max(diffuse_floor)
                    } else {
                        base_iso
                    };

                    let mut boundary_lifted = false;
                    let mut bmax = 0.0_f32;
                    if !self.periodic && self.dims.iter().all(|&d| d >= 3) {
                        bmax = self.max_boundary_abs();
                        if bmax >= iso * 0.95 && bmax < max_abs * 0.95 {
                            let safe = if bmax * 1.12 <= max_abs * 0.82 {
                                bmax * 1.12
                            } else {
                                0.5 * (bmax + max_abs)
                            };
                            if safe > iso {
                                iso = safe;
                                boundary_lifted = true;
                            }
                        }
                    }

                    let note = if boundary_lifted {
                        format!(
                            "Suggested MO iso = {} bohr^-3/2 (raised above box boundary {} to avoid clipped lobes; int |psi|^2 dV = {norm:.2})",
                            fmt_iso_short(iso),
                            fmt_iso_short(bmax),
                        )
                    } else if norm > 1e-4 && norm < 0.80 {
                        format!(
                            "Suggested MO iso = {} bohr^-3/2 (85% |psi|^2; int |psi|^2 dV = {norm:.2} < 1 — box may clip tail)",
                            fmt_iso_short(iso)
                        )
                    } else {
                        format!(
                            "Suggested MO iso = {} bohr^-3/2 (85% |psi|^2, int |psi|^2 dV = {norm:.2})",
                            fmt_iso_short(iso)
                        )
                    };
                    IsoSuggestion { iso, note }
                }
            }

            FieldKind::Density => {
                if is_parchg {
                    let iso = clamp_visible(
                        iso_for_fraction(&self.data, 0.80, |a| a).unwrap_or(0.002),
                    );
                    return IsoSuggestion {
                        iso,
                        note: format!(
                            "Suggested PARCHG iso = {} e/bohr^3 (80% enclosed charge)",
                            fmt_iso_short(iso)
                        ),
                    };
                }
                // Universal Bader/vdW envelope (0.001 e/bohr³) when the grid spans 0.001 (molecules / slabs);
                // dense periodic crystals whose minimum density stays above 0.001 fall back to 70% enclosed density.
                let vdw = 0.001f32;
                if self.min_val < vdw && self.max_val > vdw * 1.15 {
                    IsoSuggestion {
                        iso: vdw,
                        note: "Suggested vdW density iso = 0.001 e/bohr^3".into(),
                    }
                } else {
                    let span = (self.max_val - self.min_val).max(1e-6);
                    let lo = (self.min_val + span * 0.05).max(1e-6);
                    let hi = (self.max_val - span * 0.05).max(lo);
                    let iso = iso_for_fraction(&self.data, 0.70, |a| a)
                        .unwrap_or(self.min_val + span * 0.25)
                        .clamp(lo, hi);
                    IsoSuggestion {
                        iso,
                        note: format!(
                            "Suggested crystal density iso = {} e/bohr^3 (dense cell: min rho >= 0.001)",
                            fmt_iso_short(iso)
                        ),
                    }
                }
            }

            FieldKind::DensityDiff | FieldKind::SpinDensity => {
                // Vacuum-invariant 60% integrated |Δρ| (insensitive to box padding)
                let iso = clamp_visible(
                    iso_for_fraction(&self.data, 0.60, |a| a)
                        .unwrap_or_else(|| self.kind.default_iso(max_abs)),
                );
                let tag = if self.kind == FieldKind::SpinDensity {
                    "spin density"
                } else {
                    "density diff"
                };
                IsoSuggestion {
                    iso,
                    note: format!(
                        "Suggested {tag} iso = {} e/bohr^3 (60% integrated |value|)",
                        fmt_iso_short(iso)
                    ),
                }
            }

            FieldKind::Elf => {
                // Covalent bonds & lone pairs: 0.78; fall back cleanly for delocalized metallic ELF
                let above_covalent = self.data.iter().filter(|&&v| v.is_finite() && v >= 0.75).count();
                let frac_covalent = above_covalent as f64 / self.data.len().max(1) as f64;
                if self.max_val >= 0.78 && frac_covalent >= 0.005 {
                    IsoSuggestion {
                        iso: 0.78,
                        note: "Suggested ELF iso = 0.78 (localized bonds & lone pairs)".into(),
                    }
                } else {
                    let span = (self.max_val - self.min_val).max(1e-4);
                    let raw = iso_for_fraction(&self.data, 0.35, |a| a)
                        .unwrap_or(self.min_val + span * 0.65);
                    let iso = raw.clamp(
                        (self.min_val + span * 0.20).max(0.05),
                        (self.max_val - span * 0.05).max(0.05),
                    );
                    IsoSuggestion {
                        iso,
                        note: format!(
                            "Suggested metallic/delocalized ELF iso = {} (low high-ELF fraction)",
                            fmt_iso_short(iso)
                        ),
                    }
                }
            }

            FieldKind::Potential => {
                if self.native_ev {
                    // VASP LOCPOT (eV, arbitrary zero): place slightly below the 95th-percentile vacuum plateau
                    let (p50, p95) = signed_percentiles_50_95(&self.data, self.min_val, self.max_val);
                    let candidate = if p95 > 0.0 {
                        let drop = (p95 - p50).abs() * 0.15;
                        let v = p95 - drop;
                        if v > 1e-4 { v } else { p95 * 0.85 }
                    } else {
                        iso_for_fraction(&self.data, 0.50, |a| a).unwrap_or(max_abs * 0.25)
                    };
                    let iso = clamp_visible(candidate.abs());
                    IsoSuggestion {
                        iso,
                        note: format!(
                            "Suggested LOCPOT iso = {} eV (below vacuum plateau; tip: map onto density)",
                            fmt_iso_short(iso)
                        ),
                    }
                } else {
                    let iso = clamp_visible(
                        iso_for_fraction(&self.data, 0.50, |a| a).unwrap_or(0.03),
                    );
                    IsoSuggestion {
                        iso,
                        note: format!(
                            "Suggested ESP iso = {} a.u. (tip: map onto 0.001 e/bohr^3 density)",
                            fmt_iso_short(iso)
                        ),
                    }
                }
            }

            FieldKind::Other => {
                let iso = clamp_visible(
                    iso_for_fraction(&self.data, 0.60, |a| a)
                        .unwrap_or_else(|| (max_abs * 0.15).max(1e-4)),
                );
                IsoSuggestion {
                    iso,
                    note: format!("Suggested iso = {} (60% integrated weight)", fmt_iso_short(iso)),
                }
            }
        }
    }

    pub(crate) fn new(
        origin: [f64; 3],
        axes: [[f64; 3]; 3],
        dims: [usize; 3],
        data: Vec<f32>,
        kind: FieldKind,
        label: String,
        periodic: bool,
    ) -> Self {
        let (mut mn, mut mx) = (f32::INFINITY, f32::NEG_INFINITY);
        for &v in &data {
            if v.is_finite() {
                if v < mn {
                    mn = v;
                }
                if v > mx {
                    mx = v;
                }
            }
        }
        if !mn.is_finite() {
            mn = 0.0;
            mx = 0.0;
        }
        Self {
            origin,
            axes,
            dims,
            data,
            kind,
            label,
            periodic,
            native_ev: false,
            wf_gen: None,
            min_val: mn,
            max_val: mx,
        }
    }

    /// Construct a `ScalarGrid` using caller-provided extrema without rescanning `data`.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn with_range(
        origin: [f64; 3],
        axes: [[f64; 3]; 3],
        dims: [usize; 3],
        data: Vec<f32>,
        kind: FieldKind,
        label: String,
        periodic: bool,
        min_val: f32,
        max_val: f32,
    ) -> Self {
        let (mn, mx) = if min_val.is_finite() && max_val.is_finite() {
            (min_val, max_val)
        } else {
            (0.0, 0.0)
        };
        Self {
            origin,
            axes,
            dims,
            data,
            kind,
            label,
            periodic,
            native_ev: false,
            wf_gen: None,
            min_val: mn,
            max_val: mx,
        }
    }

    pub(crate) fn with_native_ev(mut self, native_ev: bool) -> Self {
        self.native_ev = native_ev;
        self
    }

    pub(crate) fn with_wf_gen(mut self, wf_gen: Option<u64>) -> Self {
        self.wf_gen = wf_gen;
        self
    }

    #[inline]
    pub(crate) fn idx(&self, i: usize, j: usize, k: usize) -> usize {
        (i * self.dims[1] + j) * self.dims[2] + k
    }

    #[inline]
    pub(crate) fn value(&self, i: usize, j: usize, k: usize) -> f32 {
        self.data[self.idx(i, j, k)]
    }

    #[inline]
    pub(crate) fn max_abs(&self) -> f32 {
        self.min_val.abs().max(self.max_val.abs())
    }

    /// Maximum finite `|value|` across the 6 outer boundary faces of this grid in O(N^(2/3)) time.
    pub(crate) fn max_boundary_abs(&self) -> f32 {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 || self.data.len() < nx * ny * nz {
            return 0.0;
        }
        let mut bmax = 0.0_f32;
        let mut upd = |v: f32| {
            if v.is_finite() {
                let a = v.abs();
                if a > bmax {
                    bmax = a;
                }
            }
        };
        for i in [0, nx - 1] {
            for j in 0..ny {
                for k in 0..nz {
                    upd(self.value(i, j, k));
                }
            }
        }
        for j in [0, ny - 1] {
            for i in 0..nx {
                for k in 0..nz {
                    upd(self.value(i, j, k));
                }
            }
        }
        for k in [0, nz - 1] {
            for i in 0..nx {
                for j in 0..ny {
                    upd(self.value(i, j, k));
                }
            }
        }
        bmax
    }

    /// Convert fractional voxel coordinates `(fx, fy, fz)` to Bohr position.
    #[inline]
    pub(crate) fn voxel_to_bohr(&self, fx: f64, fy: f64, fz: f64) -> [f64; 3] {
        [
            self.origin[0] + fx * self.axes[0][0] + fy * self.axes[1][0] + fz * self.axes[2][0],
            self.origin[1] + fx * self.axes[0][1] + fy * self.axes[1][1] + fz * self.axes[2][1],
            self.origin[2] + fx * self.axes[0][2] + fy * self.axes[1][2] + fz * self.axes[2][2],
        ]
    }

    /// Inverse of the 3x3 column matrix `M = [axes[0], axes[1], axes[2]]`.
    /// Multiplying `inv * (p - origin)` yields fractional voxel indices `[fx, fy, fz]`.
    pub(crate) fn inv_axes(&self) -> Option<[[f64; 3]; 3]> {
        invert_axes(&self.axes)
    }

    /// Inverse-transpose of `M = [axes[0], axes[1], axes[2]]` for transforming voxel gradients to Cartesian.
    pub(crate) fn inv_transpose_axes(&self) -> Option<[[f64; 3]; 3]> {
        let inv = self.inv_axes()?;
        Some([
            [inv[0][0], inv[1][0], inv[2][0]],
            [inv[0][1], inv[1][1], inv[2][1]],
            [inv[0][2], inv[1][2], inv[2][2]],
        ])
    }

    /// Trilinear interpolation at a Bohr point using precomputed `inv_axes`.
    pub(crate) fn sample_bohr_with_inv(&self, p: [f64; 3], inv: &[[f64; 3]; 3]) -> Option<f32> {
        let d = [p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]];
        let fx = inv[0][0] * d[0] + inv[0][1] * d[1] + inv[0][2] * d[2];
        let fy = inv[1][0] * d[0] + inv[1][1] * d[1] + inv[1][2] * d[2];
        let fz = inv[2][0] * d[0] + inv[2][1] * d[1] + inv[2][2] * d[2];
        self.sample_voxel(fx, fy, fz)
    }

    /// Trilinear interpolation at a Bohr point.
    #[allow(dead_code)]
    pub(crate) fn sample_bohr(&self, p: [f64; 3]) -> Option<f32> {
        let inv = self.inv_axes()?;
        self.sample_bohr_with_inv(p, &inv)
    }

    /// Trilinear interpolation at fractional voxel coordinates `(fx, fy, fz)`.
    pub(crate) fn sample_voxel(&self, fx: f64, fy: f64, fz: f64) -> Option<f32> {
        let [nx, ny, nz] = self.dims;
        if nx < 2 || ny < 2 || nz < 2 {
            return None;
        }
        let (i0, i1, tx) = self.bracket(fx, nx)?;
        let (j0, j1, ty) = self.bracket(fy, ny)?;
        let (k0, k1, tz) = self.bracket(fz, nz)?;

        let c000 = self.value(i0, j0, k0) as f64;
        let c001 = self.value(i0, j0, k1) as f64;
        let c010 = self.value(i0, j1, k0) as f64;
        let c011 = self.value(i0, j1, k1) as f64;
        let c100 = self.value(i1, j0, k0) as f64;
        let c101 = self.value(i1, j0, k1) as f64;
        let c110 = self.value(i1, j1, k0) as f64;
        let c111 = self.value(i1, j1, k1) as f64;

        let c00 = c000 + (c001 - c000) * tz;
        let c01 = c010 + (c011 - c010) * tz;
        let c10 = c100 + (c101 - c100) * tz;
        let c11 = c110 + (c111 - c110) * tz;

        let c0 = c00 + (c01 - c00) * ty;
        let c1 = c10 + (c11 - c10) * ty;
        Some((c0 + (c1 - c0) * tx) as f32)
    }

    #[inline]
    fn bracket(&self, f: f64, n: usize) -> Option<(usize, usize, f64)> {
        if self.periodic {
            let nf = n as f64;
            let w = f.rem_euclid(nf);
            let i0 = (w.floor() as usize) % n;
            let i1 = (i0 + 1) % n;
            Some((i0, i1, w - w.floor()))
        } else {
            let max_i = (n - 1) as f64;
            if f < -1e-6 || f > max_i + 1e-6 {
                return None;
            }
            let fc = f.clamp(0.0, max_i);
            let i0 = (fc.floor() as usize).min(n - 2);
            let i1 = i0 + 1;
            Some((i0, i1, fc - i0 as f64))
        }
    }

    /// Central-difference gradient in voxel space at grid node `(i, j, k)`.
    #[inline]
    fn node_gradient(&self, i: usize, j: usize, k: usize) -> [f64; 3] {
        let [nx, ny, nz] = self.dims;
        let gx = if self.periodic {
            let im = (i + nx - 1) % nx;
            let ip = (i + 1) % nx;
            0.5 * (self.value(ip, j, k) as f64 - self.value(im, j, k) as f64)
        } else if i == 0 {
            self.value(1.min(nx - 1), j, k) as f64 - self.value(0, j, k) as f64
        } else if i + 1 >= nx {
            self.value(nx - 1, j, k) as f64 - self.value(nx.saturating_sub(2), j, k) as f64
        } else {
            0.5 * (self.value(i + 1, j, k) as f64 - self.value(i - 1, j, k) as f64)
        };
        let gy = if self.periodic {
            let jm = (j + ny - 1) % ny;
            let jp = (j + 1) % ny;
            0.5 * (self.value(i, jp, k) as f64 - self.value(i, jm, k) as f64)
        } else if j == 0 {
            self.value(i, 1.min(ny - 1), k) as f64 - self.value(i, 0, k) as f64
        } else if j + 1 >= ny {
            self.value(i, ny - 1, k) as f64 - self.value(i, ny.saturating_sub(2), k) as f64
        } else {
            0.5 * (self.value(i, j + 1, k) as f64 - self.value(i, j - 1, k) as f64)
        };
        let gz = if self.periodic {
            let km = (k + nz - 1) % nz;
            let kp = (k + 1) % nz;
            0.5 * (self.value(i, j, kp) as f64 - self.value(i, j, km) as f64)
        } else if k == 0 {
            self.value(i, j, 1.min(nz - 1)) as f64 - self.value(i, j, 0) as f64
        } else if k + 1 >= nz {
            self.value(i, j, nz - 1) as f64 - self.value(i, j, nz.saturating_sub(2)) as f64
        } else {
            0.5 * (self.value(i, j, k + 1) as f64 - self.value(i, j, k - 1) as f64)
        };
        [gx, gy, gz]
    }

    /// Trilinearly interpolated voxel-space gradient at `(fx, fy, fz)`.
    pub(crate) fn gradient_voxel(&self, fx: f64, fy: f64, fz: f64) -> [f64; 3] {
        let [nx, ny, nz] = self.dims;
        let clamp_bracket = |f: f64, n: usize| -> (usize, usize, f64) {
            if self.periodic {
                let w = f.rem_euclid(n as f64);
                let i0 = (w.floor() as usize) % n;
                (i0, (i0 + 1) % n, w - w.floor())
            } else {
                let fc = f.clamp(0.0, (n - 1) as f64);
                let i0 = (fc.floor() as usize).min(n.saturating_sub(2));
                let i1 = (i0 + 1).min(n - 1);
                (i0, i1, fc - i0 as f64)
            }
        };
        let (i0, i1, tx) = clamp_bracket(fx, nx);
        let (j0, j1, ty) = clamp_bracket(fy, ny);
        let (k0, k1, tz) = clamp_bracket(fz, nz);

        let g000 = self.node_gradient(i0, j0, k0);
        let g001 = self.node_gradient(i0, j0, k1);
        let g010 = self.node_gradient(i0, j1, k0);
        let g011 = self.node_gradient(i0, j1, k1);
        let g100 = self.node_gradient(i1, j0, k0);
        let g101 = self.node_gradient(i1, j0, k1);
        let g110 = self.node_gradient(i1, j1, k0);
        let g111 = self.node_gradient(i1, j1, k1);

        let mut out = [0.0f64; 3];
        for c in 0..3 {
            let c00 = g000[c] + (g001[c] - g000[c]) * tz;
            let c01 = g010[c] + (g011[c] - g010[c]) * tz;
            let c10 = g100[c] + (g101[c] - g100[c]) * tz;
            let c11 = g110[c] + (g111[c] - g110[c]) * tz;
            let c0 = c00 + (c01 - c00) * ty;
            let c1 = c10 + (c11 - c10) * ty;
            out[c] = c0 + (c1 - c0) * tx;
        }
        out
    }

    /// Volume of one voxel in Bohr^3: `|det([axes[0], axes[1], axes[2]])|`.
    #[allow(dead_code)]
    pub(crate) fn voxel_volume(&self) -> f64 {
        let a = self.axes[0];
        let b = self.axes[1];
        let c = self.axes[2];
        let det = a[0] * (b[1] * c[2] - b[2] * c[1])
            - a[1] * (b[0] * c[2] - b[2] * c[0])
            + a[2] * (b[0] * c[1] - b[1] * c[0]);
        det.abs()
    }

    /// Numerical integral `sum(data) * voxel_volume()` in Bohr^3 units.
    #[allow(dead_code)]
    pub(crate) fn integrate(&self) -> f64 {
        let sum: f64 = self.data.iter().map(|&v| v as f64).sum();
        sum * self.voxel_volume()
    }

    /// True if two grids share identical dimensions, origin, and axis vectors (within 1e-4 Bohr).
    pub(crate) fn same_grid(&self, other: &ScalarGrid) -> bool {
        if self.dims != other.dims {
            return false;
        }
        for c in 0..3 {
            if (self.origin[c] - other.origin[c]).abs() > 1e-4 {
                return false;
            }
            for a in 0..3 {
                if (self.axes[a][c] - other.axes[a][c]).abs() > 1e-4 {
                    return false;
                }
            }
        }
        true
    }

    /// Linear combination `a * self + b * other`. Uses direct elementwise math when grids match,
    /// otherwise trilinearly resamples `other` onto `self`'s grid.
    pub(crate) fn combine(
        &self,
        other: &ScalarGrid,
        a: f32,
        b: f32,
        label: String,
        kind: FieldKind,
    ) -> Option<ScalarGrid> {
        if let (Some(ga), Some(gb)) = (self.wf_gen, other.wf_gen)
            && ga != gb
        {
            return None;
        }
        let wf_gen = self.wf_gen.or(other.wf_gen);
        let data = if self.same_grid(other) {
            self.data
                .iter()
                .zip(&other.data)
                .map(|(&va, &vb)| a * va + b * vb)
                .collect()
        } else {
            let inv = other.inv_axes()?;
            let [nx, ny, nz] = self.dims;
            let mut out = Vec::with_capacity(self.data.len());
            for i in 0..nx {
                for j in 0..ny {
                    for k in 0..nz {
                        let p = self.voxel_to_bohr(i as f64, j as f64, k as f64);
                        let vb = other.sample_bohr_with_inv(p, &inv).unwrap_or(0.0);
                        let va = self.value(i, j, k);
                        out.push(a * va + b * vb);
                    }
                }
            }
            out
        };
        Some(
            ScalarGrid::new(
                self.origin,
                self.axes,
                self.dims,
                data,
                kind,
                label,
                self.periodic,
            )
            .with_native_ev(self.native_ev)
            .with_wf_gen(wf_gen),
        )
    }

    /// Return a scaled copy of this grid (`factor * self`).
    #[cfg(test)]
    pub(crate) fn scale(&self, factor: f32, label: String) -> ScalarGrid {
        let data = self.data.iter().map(|&v| v * factor).collect();
        ScalarGrid::new(
            self.origin,
            self.axes,
            self.dims,
            data,
            self.kind,
            label,
            self.periodic,
        )
        .with_native_ev(self.native_ev)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_grid_with_range_preserves_given_extrema() {
        let g = ScalarGrid::with_range(
            [0.0; 3],
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            [1, 1, 2],
            vec![1.0, 2.0],
            FieldKind::Density,
            "t".into(),
            false,
            1.0,
            2.0,
        );
        assert_eq!((g.min_val, g.max_val), (1.0, 2.0));
    }
}
