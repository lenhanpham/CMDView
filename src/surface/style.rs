//! Surface appearance presets, material parameters, color palettes, and display units.

use crate::chem::grid::{FieldKind, HARTREE_TO_EV, HARTREE_TO_KCAL};
use crate::surface::ColormapKind;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SurfacePreset {
    Classic,
    SoftOutline,
    Glass,
    Satin,
    Toon,
    Mesh,
    Dots,
    Publication,
}

impl SurfacePreset {
    pub(crate) const ALL: [SurfacePreset; 8] = [
        SurfacePreset::Classic,
        SurfacePreset::SoftOutline,
        SurfacePreset::Glass,
        SurfacePreset::Satin,
        SurfacePreset::Toon,
        SurfacePreset::Mesh,
        SurfacePreset::Dots,
        SurfacePreset::Publication,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            SurfacePreset::Classic => "Classic",
            SurfacePreset::SoftOutline => "Soft Outline",
            SurfacePreset::Glass => "Glass",
            SurfacePreset::Satin => "Satin",
            SurfacePreset::Toon => "Toon",
            SurfacePreset::Mesh => "Mesh",
            SurfacePreset::Dots => "Dots",
            SurfacePreset::Publication => "Publication",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TransparencyMode {
    FrontLayer,
    AllLayers,
}

impl TransparencyMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            TransparencyMode::FrontLayer => "Front",
            TransparencyMode::AllLayers => "All",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LobeMode {
    Both,
    PositiveOnly,
    NegativeOnly,
}

impl LobeMode {
    pub(crate) fn label(self) -> &'static str {
        match self {
            LobeMode::Both => "+/-",
            LobeMode::PositiveOnly => "+ only",
            LobeMode::NegativeOnly => "- only",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum DisplayUnits {
    AtomicUnits,
    KcalMol,
    Ev,
}

impl DisplayUnits {
    pub(crate) const ALL: [DisplayUnits; 3] = [
        DisplayUnits::AtomicUnits,
        DisplayUnits::KcalMol,
        DisplayUnits::Ev,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            DisplayUnits::AtomicUnits => "a.u.",
            DisplayUnits::KcalMol => "kcal/mol",
            DisplayUnits::Ev => "eV",
        }
    }

    pub(crate) fn factor_from_au(self) -> f32 {
        match self {
            DisplayUnits::AtomicUnits => 1.0,
            DisplayUnits::KcalMol => HARTREE_TO_KCAL as f32,
            DisplayUnits::Ev => HARTREE_TO_EV as f32,
        }
    }

    /// Convert from native field units (either eV when `native_ev = true`, or a.u. otherwise).
    pub(crate) fn factor_from_native(self, native_ev: bool) -> f32 {
        if native_ev {
            match self {
                DisplayUnits::AtomicUnits => (1.0 / HARTREE_TO_EV) as f32,
                DisplayUnits::KcalMol => (HARTREE_TO_KCAL / HARTREE_TO_EV) as f32,
                DisplayUnits::Ev => 1.0,
            }
        } else {
            self.factor_from_au()
        }
    }
}

/// Harmonious positive/negative lobe color pairs: (name, pos_rgb, neg_rgb).
pub(crate) const LOBE_PALETTES: &[(&str, u32, u32)] = &[
    ("Blue / Red", 0x2563eb, 0xdc2626),
    ("Teal / Orange", 0x0d9488, 0xea580c),
    ("Purple / Gold", 0x7c3aed, 0xd97706),
    ("Green / Magenta", 0x16a34a, 0xdb2777),
    ("Pastel Gold / Lavender", 0xf4c56c, 0x8d82d6),
    ("Cobalt / Coral", 0x3b82f6, 0xf87171),
];

/// Individual quick-pick color swatches for custom (+) or (-) lobe coloring.
pub(crate) const SWATCH_COLORS: &[u32] = &[
    0x2563eb, 0x0ea5e9, 0x0d9488, 0x16a34a, 0xf4c56c, 0xea580c, 0xdc2626, 0xdb2777, 0x8d82d6,
    0x64748b,
];

/// Full appearance configuration for a volumetric surface.
#[derive(Clone, Debug)]
pub(crate) struct Appearance {
    pub(crate) preset: SurfacePreset,
    pub(crate) lobe_mode: LobeMode,
    pub(crate) opacity: f32,
    pub(crate) pos_color: u32,
    pub(crate) neg_color: u32,
    pub(crate) ambient: f32,
    pub(crate) diffuse: f32,
    pub(crate) specular: f32,
    pub(crate) shininess: f32,
    pub(crate) rim_strength: f32,
    pub(crate) outline: bool,
    pub(crate) outline_width: f32,
    pub(crate) outline_color: u32,
    pub(crate) cel_bands: u8,
    pub(crate) wireframe: bool,
    pub(crate) mesh_overlay: bool,
    pub(crate) dots: bool,
    pub(crate) flat_shading: bool,
    pub(crate) layer_mode: TransparencyMode,
    pub(crate) colormap: ColormapKind,
    pub(crate) colormap_reverse: bool,
    pub(crate) map_min: f32,
    pub(crate) map_max: f32,
    pub(crate) map_auto: bool,
    pub(crate) map_units: DisplayUnits,
}

impl Appearance {
    pub(crate) fn for_field(kind: FieldKind, min_val: f32, max_val: f32) -> Self {
        let mut app = Self::from_preset(SurfacePreset::Satin);
        app.lobe_mode = if kind.default_signed(min_val, max_val) {
            LobeMode::Both
        } else {
            LobeMode::PositiveOnly
        };
        if matches!(kind, FieldKind::Orbital | FieldKind::SpinDensity | FieldKind::DensityDiff) {
            app.pos_color = 0x2563eb;
            app.neg_color = 0xdc2626;
            app.opacity = 0.85;
        } else if matches!(kind, FieldKind::Density | FieldKind::Elf) {
            app.pos_color = 0x3b82f6;
            app.opacity = 0.72;
        }
        // Keep border lines consistently OFF by default across all surface types
        app.outline = false;
        app
    }

    pub(crate) fn from_preset(preset: SurfacePreset) -> Self {
        let mut a = Self {
            preset,
            lobe_mode: LobeMode::Both,
            opacity: 1.0,
            pos_color: 0x2563eb,
            neg_color: 0xdc2626,
            ambient: 0.28,
            diffuse: 0.72,
            specular: 0.45,
            shininess: 36.0,
            rim_strength: 0.0,
            outline: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
            cel_bands: 0,
            wireframe: false,
            mesh_overlay: false,
            dots: false,
            flat_shading: false,
            layer_mode: TransparencyMode::FrontLayer,
            colormap: ColormapKind::RedWhiteBlue,
            colormap_reverse: false,
            map_min: -0.05,
            map_max: 0.05,
            map_auto: true,
            map_units: DisplayUnits::AtomicUnits,
        };
        a.apply_preset(preset);
        a
    }

    /// Apply a preset's visual styling while preserving lobe mode and mapping settings.
    pub(crate) fn apply_preset(&mut self, preset: SurfacePreset) {
        self.preset = preset;
        self.wireframe = false;
        self.dots = false;
        self.mesh_overlay = false;
        self.cel_bands = 0;
        self.flat_shading = false;
        self.rim_strength = 0.0;
        self.outline = false;
        self.outline_color = 0x1e293b;
        match preset {
            SurfacePreset::Classic => {
                self.opacity = 1.0;
                self.pos_color = 0x2563eb;
                self.neg_color = 0xdc2626;
                self.ambient = 0.25;
                self.diffuse = 0.75;
                self.specular = 0.50;
                self.shininess = 40.0;
            }
            SurfacePreset::SoftOutline => {
                self.opacity = 0.90;
                self.pos_color = 0xf4c56c;
                self.neg_color = 0x8d82d6;
                self.ambient = 0.45;
                self.diffuse = 0.55;
                self.specular = 0.15;
                self.shininess = 18.0;
                self.outline = true;
                self.outline_width = 1.5;
                self.outline_color = 0x27272a;
            }
            SurfacePreset::Glass => {
                self.opacity = 0.35;
                self.pos_color = 0x3b82f6;
                self.neg_color = 0xef4444;
                self.ambient = 0.20;
                self.diffuse = 0.55;
                self.specular = 0.90;
                self.shininess = 72.0;
                self.rim_strength = 0.80;
            }
            SurfacePreset::Satin => {
                self.opacity = 0.72;
                self.pos_color = 0x2563eb;
                self.neg_color = 0xea580c;
                self.ambient = 0.32;
                self.diffuse = 0.68;
                self.specular = 0.35;
                self.shininess = 12.0;
                self.rim_strength = 0.15;
            }
            SurfacePreset::Toon => {
                self.opacity = 1.0;
                self.pos_color = 0x3b82f6;
                self.neg_color = 0xf87171;
                self.ambient = 0.35;
                self.diffuse = 0.65;
                self.specular = 0.15;
                self.shininess = 24.0;
                self.cel_bands = 3;
                self.outline = true;
                self.outline_width = 2.0;
                self.outline_color = 0x111827;
            }
            SurfacePreset::Mesh => {
                self.opacity = 0.95;
                self.pos_color = 0x2563eb;
                self.neg_color = 0xdc2626;
                self.wireframe = true;
                self.ambient = 0.55;
                self.diffuse = 0.45;
                self.specular = 0.0;
            }
            SurfacePreset::Dots => {
                self.opacity = 0.95;
                self.pos_color = 0x2563eb;
                self.neg_color = 0xdc2626;
                self.dots = true;
                self.ambient = 0.60;
                self.diffuse = 0.40;
                self.specular = 0.0;
            }
            SurfacePreset::Publication => {
                self.opacity = 1.0;
                self.pos_color = 0x1d4ed8;
                self.neg_color = 0xb91c1c;
                self.ambient = 0.36;
                self.diffuse = 0.64;
                self.specular = 0.20;
                self.shininess = 22.0;
                self.outline = true;
                self.outline_width = 1.0;
                self.outline_color = 0x1f2937;
            }
        }
    }
}
