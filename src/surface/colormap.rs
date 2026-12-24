//! Mathematical colormaps for scalar-mapped molecular surfaces (e.g., electrostatic potential).

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ColormapKind {
    RedWhiteBlue,
    Spectrum,
    Thermal,
    Perceptual,
    Grayscale,
}

impl ColormapKind {
    pub(crate) const ALL: [ColormapKind; 5] = [
        ColormapKind::RedWhiteBlue,
        ColormapKind::Spectrum,
        ColormapKind::Thermal,
        ColormapKind::Perceptual,
        ColormapKind::Grayscale,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            ColormapKind::RedWhiteBlue => "R-W-B",
            ColormapKind::Spectrum => "Spectrum",
            ColormapKind::Thermal => "Thermal",
            ColormapKind::Perceptual => "Perceptual",
            ColormapKind::Grayscale => "Gray",
        }
    }

    /// Map normalized parameter `t` in `[0.0, 1.0]` to `0x00RRGGBB`.
    pub(crate) fn sample(self, t: f32, reverse: bool) -> u32 {
        let u = t.clamp(0.0, 1.0);
        let u = if reverse { 1.0 - u } else { u };
        let stops: &[(f32, [f32; 3])] = match self {
            ColormapKind::RedWhiteBlue => &[
                (0.00, [0.80, 0.12, 0.14]),
                (0.25, [0.94, 0.48, 0.42]),
                (0.50, [0.97, 0.97, 0.98]),
                (0.75, [0.42, 0.64, 0.94]),
                (1.00, [0.12, 0.30, 0.80]),
            ],
            ColormapKind::Spectrum => &[
                (0.00, [0.86, 0.14, 0.14]),
                (0.25, [0.95, 0.78, 0.12]),
                (0.50, [0.16, 0.78, 0.36]),
                (0.75, [0.10, 0.72, 0.86]),
                (1.00, [0.16, 0.30, 0.86]),
            ],
            ColormapKind::Thermal => &[
                (0.00, [0.06, 0.04, 0.14]),
                (0.28, [0.58, 0.10, 0.24]),
                (0.58, [0.92, 0.44, 0.08]),
                (0.82, [0.98, 0.84, 0.22]),
                (1.00, [0.99, 0.99, 0.92]),
            ],
            ColormapKind::Perceptual => &[
                (0.00, [0.14, 0.12, 0.36]),
                (0.25, [0.14, 0.34, 0.56]),
                (0.50, [0.12, 0.58, 0.54]),
                (0.75, [0.46, 0.78, 0.34]),
                (1.00, [0.96, 0.90, 0.22]),
            ],
            ColormapKind::Grayscale => &[
                (0.00, [0.10, 0.10, 0.12]),
                (0.50, [0.54, 0.54, 0.56]),
                (1.00, [0.95, 0.95, 0.96]),
            ],
        };
        eval_stops(stops, u)
    }

    /// Map a raw scalar value using `[vmin, vmax]` range.
    pub(crate) fn sample_value(self, v: f32, vmin: f32, vmax: f32, reverse: bool) -> u32 {
        let span = vmax - vmin;
        let t = if span.abs() < 1e-12 {
            0.5
        } else {
            (v - vmin) / span
        };
        self.sample(t, reverse)
    }
}

fn eval_stops(stops: &[(f32, [f32; 3])], u: f32) -> u32 {
    for w in stops.windows(2) {
        let (t0, c0) = w[0];
        let (t1, c1) = w[1];
        if u <= t1 || t1 >= 1.0 {
            let f = if (t1 - t0).abs() < 1e-6 {
                0.0
            } else {
                ((u - t0) / (t1 - t0)).clamp(0.0, 1.0)
            };
            let r = ((c0[0] + (c1[0] - c0[0]) * f) * 255.0).round().clamp(0.0, 255.0) as u32;
            let g = ((c0[1] + (c1[1] - c0[1]) * f) * 255.0).round().clamp(0.0, 255.0) as u32;
            let b = ((c0[2] + (c1[2] - c0[2]) * f) * 255.0).round().clamp(0.0, 255.0) as u32;
            return (r << 16) | (g << 8) | b;
        }
    }
    let last = stops.last().map_or([0.5; 3], |s| s.1);
    let r = (last[0] * 255.0) as u32;
    let g = (last[1] * 255.0) as u32;
    let b = (last[2] * 255.0) as u32;
    (r << 16) | (g << 8) | b
}
