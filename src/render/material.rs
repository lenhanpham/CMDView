//! Physically based material library, lighting presets, and backend-agnostic render settings.

/// Procedural surface pattern evaluated in object space (no texture swimming under rotation).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
#[allow(dead_code)]
pub(crate) enum PatternKind {
    None = 0,
    Brushed = 1,
    Wood = 2,
    Marble = 3,
}

/// Curated CMDView material presets (shared by GPU shaders and path tracer).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MaterialPreset {
    Plastic,
    Matte,
    Rubber,
    GlossyCandy,
    Ceramic,
    Metal,
    BrushedMetal,
    Chrome,
    Gold,
    Copper,
    Silver,
    Glass,
    FrostedGlass,
    Wood,
    Marble,
    Velvet,
    Pearl,
    Toon,
    Flat,
}

impl MaterialPreset {
    pub(crate) const ALL: [MaterialPreset; 19] = [
        MaterialPreset::Plastic,
        MaterialPreset::Matte,
        MaterialPreset::Rubber,
        MaterialPreset::GlossyCandy,
        MaterialPreset::Ceramic,
        MaterialPreset::Metal,
        MaterialPreset::BrushedMetal,
        MaterialPreset::Chrome,
        MaterialPreset::Gold,
        MaterialPreset::Copper,
        MaterialPreset::Silver,
        MaterialPreset::Glass,
        MaterialPreset::FrostedGlass,
        MaterialPreset::Wood,
        MaterialPreset::Marble,
        MaterialPreset::Velvet,
        MaterialPreset::Pearl,
        MaterialPreset::Toon,
        MaterialPreset::Flat,
    ];

    pub(crate) fn index(self) -> u16 {
        match self {
            MaterialPreset::Plastic => 0,
            MaterialPreset::Matte => 1,
            MaterialPreset::Rubber => 2,
            MaterialPreset::GlossyCandy => 3,
            MaterialPreset::Ceramic => 4,
            MaterialPreset::Metal => 5,
            MaterialPreset::BrushedMetal => 6,
            MaterialPreset::Chrome => 7,
            MaterialPreset::Gold => 8,
            MaterialPreset::Copper => 9,
            MaterialPreset::Silver => 10,
            MaterialPreset::Glass => 11,
            MaterialPreset::FrostedGlass => 12,
            MaterialPreset::Wood => 13,
            MaterialPreset::Marble => 14,
            MaterialPreset::Velvet => 15,
            MaterialPreset::Pearl => 16,
            MaterialPreset::Toon => 17,
            MaterialPreset::Flat => 18,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        match self {
            MaterialPreset::Plastic => "Plastic",
            MaterialPreset::Matte => "Matte",
            MaterialPreset::Rubber => "Rubber",
            MaterialPreset::GlossyCandy => "Glossy Candy",
            MaterialPreset::Ceramic => "Ceramic",
            MaterialPreset::Metal => "Metal",
            MaterialPreset::BrushedMetal => "Brushed Metal",
            MaterialPreset::Chrome => "Chrome",
            MaterialPreset::Gold => "Gold",
            MaterialPreset::Copper => "Copper",
            MaterialPreset::Silver => "Silver",
            MaterialPreset::Glass => "Glass",
            MaterialPreset::FrostedGlass => "Frosted Glass",
            MaterialPreset::Wood => "Wood",
            MaterialPreset::Marble => "Marble",
            MaterialPreset::Velvet => "Velvet",
            MaterialPreset::Pearl => "Pearl",
            MaterialPreset::Toon => "Toon",
            MaterialPreset::Flat => "Flat",
        }
    }

    /// Return physically based shading parameters for this preset.
    #[allow(dead_code)]
    pub(crate) fn params(self) -> MaterialParams {
        let base = MaterialParams::default();
        match self {
            MaterialPreset::Plastic => MaterialParams { roughness: 0.25, clearcoat: 0.30, ..base },
            MaterialPreset::Matte => MaterialParams { roughness: 0.90, ..base },
            MaterialPreset::Rubber => MaterialParams { roughness: 0.70, sheen: 0.20, ..base },
            MaterialPreset::GlossyCandy => MaterialParams {
                roughness: 0.10,
                wrap_diffuse: 0.35,
                clearcoat: 0.60,
                ..base
            },
            MaterialPreset::Ceramic => MaterialParams { roughness: 0.40, clearcoat: 1.00, ..base },
            MaterialPreset::Metal => MaterialParams { metallic: 1.0, roughness: 0.30, ..base },
            MaterialPreset::BrushedMetal => MaterialParams {
                metallic: 1.0,
                roughness: 0.32,
                anisotropy: 0.75,
                pattern: PatternKind::Brushed as u32,
                pattern_scale: 8.0,
                ..base
            },
            MaterialPreset::Chrome => MaterialParams { metallic: 1.0, roughness: 0.04, ..base },
            MaterialPreset::Gold => MaterialParams {
                metallic: 1.0,
                roughness: 0.18,
                tint_rgb: [1.0, 0.78, 0.34],
                use_tint: 1,
                ..base
            },
            MaterialPreset::Copper => MaterialParams {
                metallic: 1.0,
                roughness: 0.22,
                tint_rgb: [0.95, 0.64, 0.54],
                use_tint: 1,
                ..base
            },
            MaterialPreset::Silver => MaterialParams {
                metallic: 1.0,
                roughness: 0.12,
                tint_rgb: [0.97, 0.96, 0.91],
                use_tint: 1,
                ..base
            },
            MaterialPreset::Glass => MaterialParams {
                roughness: 0.04,
                transmission: 1.0,
                ior: 1.50,
                clearcoat: 0.85,
                ..base
            },
            MaterialPreset::FrostedGlass => MaterialParams {
                roughness: 0.40,
                transmission: 0.92,
                ior: 1.50,
                clearcoat: 0.25,
                ..base
            },
            MaterialPreset::Wood => MaterialParams {
                roughness: 0.55,
                clearcoat: 0.15,
                pattern: PatternKind::Wood as u32,
                pattern_scale: 3.5,
                ..base
            },
            MaterialPreset::Marble => MaterialParams {
                roughness: 0.18,
                clearcoat: 0.45,
                pattern: PatternKind::Marble as u32,
                pattern_scale: 2.5,
                ..base
            },
            MaterialPreset::Velvet => MaterialParams { roughness: 0.80, sheen: 1.0, ..base },
            MaterialPreset::Pearl => MaterialParams {
                roughness: 0.20,
                clearcoat: 0.50,
                iridescence: 0.85,
                ..base
            },
            MaterialPreset::Toon => MaterialParams { roughness: 0.65, cel_bands: 4, ..base },
            MaterialPreset::Flat => MaterialParams { unlit: 1, ..base },
        }
    }
}

/// GPU-uploadable material record (`#[repr(C)]`, 80 bytes = 5 x vec4).
#[derive(Clone, Copy, Debug)]
#[repr(C)]
#[allow(dead_code)]
pub(crate) struct MaterialParams {
    pub(crate) metallic: f32,
    pub(crate) roughness: f32,
    pub(crate) clearcoat: f32,
    pub(crate) sheen: f32,
    pub(crate) transmission: f32,
    pub(crate) ior: f32,
    pub(crate) anisotropy: f32,
    pub(crate) iridescence: f32,
    pub(crate) wrap_diffuse: f32,
    pub(crate) pattern_scale: f32,
    pub(crate) pattern: u32,
    pub(crate) cel_bands: u32,
    pub(crate) tint_rgb: [f32; 3],
    pub(crate) use_tint: u32,
    pub(crate) unlit: u32,
    pub(crate) _pad: [u32; 3],
}

impl Default for MaterialParams {
    fn default() -> Self {
        Self {
            metallic: 0.0,
            roughness: 0.35,
            clearcoat: 0.0,
            sheen: 0.0,
            transmission: 0.0,
            ior: 1.5,
            anisotropy: 0.0,
            iridescence: 0.0,
            wrap_diffuse: 0.0,
            pattern_scale: 1.0,
            pattern: PatternKind::None as u32,
            cel_bands: 0,
            tint_rgb: [1.0, 1.0, 1.0],
            use_tint: 0,
            unlit: 0,
            _pad: [0; 3],
        }
    }
}

/// Multi-light rig presets.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum LightPreset {
    Headlight,
    StudioThreePoint,
    SoftBox,
    Sunlight,
    Overcast,
    RimBacklit,
    Flat,
}

impl LightPreset {
    pub(crate) const ALL: [LightPreset; 7] = [
        LightPreset::Headlight,
        LightPreset::StudioThreePoint,
        LightPreset::SoftBox,
        LightPreset::Sunlight,
        LightPreset::Overcast,
        LightPreset::RimBacklit,
        LightPreset::Flat,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            LightPreset::Headlight => "Headlight",
            LightPreset::StudioThreePoint => "Studio 3-Point",
            LightPreset::SoftBox => "Soft Box",
            LightPreset::Sunlight => "Sunlight",
            LightPreset::Overcast => "Overcast",
            LightPreset::RimBacklit => "Rim / Backlit",
            LightPreset::Flat => "Flat",
        }
    }

    /// Curated `(key_azimuth_deg, key_elevation_deg, key_intensity, exposure)` values for this preset.
    pub(crate) fn suggested_sliders(self) -> (f32, f32, f32, f32) {
        match self {
            LightPreset::Headlight => (-32.0, 32.0, 1.00, 1.05),
            LightPreset::StudioThreePoint => (-38.0, 36.0, 1.05, 1.00),
            LightPreset::SoftBox => (-24.0, 48.0, 0.95, 1.02),
            LightPreset::Sunlight => (-45.0, 42.0, 0.90, 0.95),
            LightPreset::Overcast => (-20.0, 55.0, 1.10, 1.08),
            LightPreset::RimBacklit => (-30.0, 25.0, 1.00, 1.05),
            LightPreset::Flat => (0.0, 20.0, 0.85, 1.10),
        }
    }
}

/// Real-time quality tiers.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum QualityPreset {
    Performance,
    Balanced,
    High,
    Ultra,
}

impl QualityPreset {
    pub(crate) const ALL: [QualityPreset; 4] = [
        QualityPreset::Performance,
        QualityPreset::Balanced,
        QualityPreset::High,
        QualityPreset::Ultra,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            QualityPreset::Performance => "Performance",
            QualityPreset::Balanced => "Balanced",
            QualityPreset::High => "High",
            QualityPreset::Ultra => "Ultra",
        }
    }

    pub(crate) fn next(self) -> Self {
        match self {
            QualityPreset::Performance => QualityPreset::Balanced,
            QualityPreset::Balanced => QualityPreset::High,
            QualityPreset::High => QualityPreset::Ultra,
            QualityPreset::Ultra => QualityPreset::Performance,
        }
    }

    /// Number of idle progressive accumulation frames (0 = no idle refinement).
    #[allow(dead_code)]
    pub(crate) fn refinement_samples(self) -> u32 {
        match self {
            QualityPreset::Performance => 0,
            QualityPreset::Balanced => 16,
            QualityPreset::High => 64,
            QualityPreset::Ultra => 256,
        }
    }

    /// Shadow map resolution for this quality tier.
    #[allow(dead_code)]
    pub(crate) fn shadow_map_size(self) -> u32 {
        match self {
            QualityPreset::Performance => 0,
            QualityPreset::Balanced => 2048,
            QualityPreset::High => 4096,
            QualityPreset::Ultra => 4096,
        }
    }
}

/// Scene background mode.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[allow(dead_code)]
pub(crate) enum BackgroundStyle {
    Solid(u32),
    VerticalGradient { top: u32, bottom: u32 },
    RadialVignette { center: u32, edge: u32 },
    Transparent,
}

impl BackgroundStyle {
    pub(crate) fn primary_rgb(self) -> u32 {
        match self {
            BackgroundStyle::Solid(c) => c,
            BackgroundStyle::VerticalGradient { top, .. } => top,
            BackgroundStyle::RadialVignette { center, .. } => center,
            BackgroundStyle::Transparent => 0xffffff,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn secondary_rgb(self) -> u32 {
        match self {
            BackgroundStyle::Solid(c) => c,
            BackgroundStyle::VerticalGradient { bottom, .. } => bottom,
            BackgroundStyle::RadialVignette { edge, .. } => edge,
            BackgroundStyle::Transparent => 0xffffff,
        }
    }

    #[allow(dead_code)]
    pub(crate) fn mode_code(self) -> u32 {
        match self {
            BackgroundStyle::Solid(_) => 0,
            BackgroundStyle::VerticalGradient { .. } => 1,
            BackgroundStyle::RadialVignette { .. } => 2,
            BackgroundStyle::Transparent => 3,
        }
    }
}

/// One directional light source (direction points FROM surface TOWARD light).
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct LightSpec {
    pub(crate) dir: [f32; 3],
    pub(crate) color: [f32; 3],
    pub(crate) intensity: f32,
}

/// Resolved 4-light rig + hemisphere environment parameters ready for GPU upload.
#[derive(Clone, Copy, Debug)]
#[allow(dead_code)]
pub(crate) struct LightRig {
    pub(crate) lights: [LightSpec; 4],
    pub(crate) ambient_sky: [f32; 3],
    pub(crate) ambient_ground: [f32; 3],
    pub(crate) ambient_strength: f32,
    pub(crate) env_strength: f32,
}

/// Visual rendering settings shared across CPU and GPU backends.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RenderSettings {
    pub(crate) atom_material: MaterialPreset,
    pub(crate) bond_material: MaterialPreset,
    pub(crate) metal_elements_auto: bool,
    pub(crate) light_preset: LightPreset,
    pub(crate) key_azimuth_deg: f32,
    pub(crate) key_elevation_deg: f32,
    pub(crate) key_intensity: f32,
    pub(crate) shadow_softness: f32,
    pub(crate) quality: QualityPreset,
    pub(crate) background: BackgroundStyle,
    pub(crate) shadows: bool,
    pub(crate) ambient_occlusion: bool,
    pub(crate) outlines: bool,
    pub(crate) outline_width: f32,
    #[allow(dead_code)]
    pub(crate) outline_color: u32,
    pub(crate) depth_cue: bool,
    pub(crate) depth_cue_strength: f32,
    pub(crate) exposure: f32,
    pub(crate) camera_fixed_lights: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            atom_material: MaterialPreset::Plastic,
            bond_material: MaterialPreset::Plastic,
            metal_elements_auto: false,
            light_preset: LightPreset::Headlight,
            key_azimuth_deg: -32.0,
            key_elevation_deg: 32.0,
            key_intensity: 1.0,
            shadow_softness: 0.45,
            quality: QualityPreset::Balanced,
            background: BackgroundStyle::Solid(0xffffff),
            shadows: false,
            ambient_occlusion: false,
            outlines: false,
            outline_width: 1.5,
            outline_color: 0x1e293b,
            depth_cue: false,
            depth_cue_strength: 0.45,
            exposure: 1.0,
            camera_fixed_lights: true,
        }
    }
}

impl RenderSettings {
    /// Returns `true` when any high-quality PBR/lighting/effect feature is active (disabling legacy Headlight fast path).
    #[allow(dead_code)]
    pub(crate) fn uses_pbr(&self) -> bool {
        self.light_preset != LightPreset::Headlight
            || self.atom_material != MaterialPreset::Plastic
            || self.bond_material != MaterialPreset::Plastic
            || self.metal_elements_auto
            || self.shadows
            || self.ambient_occlusion
            || self.outlines
            || self.depth_cue
            || !matches!(self.background, BackgroundStyle::Solid(_))
            || !self.camera_fixed_lights
            || (self.key_azimuth_deg - -32.0).abs() > 1e-3
            || (self.key_elevation_deg - 32.0).abs() > 1e-3
            || (self.key_intensity - 1.0).abs() > 1e-3
            || (self.exposure - 1.0).abs() > 1e-3
    }

    /// Returns `true` when 3D volumetric surfaces should use the multi-light PBR rig instead of
    /// default Headlight shading. Switching atom/bond materials while Lighting stays on default
    /// Headlight must not alter 3D surface lighting.
    #[allow(dead_code)]
    pub(crate) fn surface_uses_pbr_lighting(&self) -> bool {
        self.light_preset != LightPreset::Headlight
            || (self.shadows && self.quality != QualityPreset::Performance)
            || !self.camera_fixed_lights
            || (self.key_azimuth_deg - -32.0).abs() > 1e-3
            || (self.key_elevation_deg - 32.0).abs() > 1e-3
            || (self.key_intensity - 1.0).abs() > 1e-3
            || (self.exposure - 1.0).abs() > 1e-3
    }

    /// Compute the normalized key-light direction vector from `(key_azimuth_deg, key_elevation_deg)`.
    #[allow(dead_code)]
    pub(crate) fn key_light_dir(&self) -> [f32; 3] {
        let az = self.key_azimuth_deg.to_radians();
        let el = self.key_elevation_deg.clamp(-85.0, 85.0).to_radians();
        let ce = el.cos();
        normalize3([ce * az.sin(), el.sin(), ce * az.cos()])
    }

    /// Resolve the active 4-light rig for the current preset and user key-light sliders.
    #[allow(dead_code)]
    pub(crate) fn build_light_rig(&self) -> LightRig {
        let key_dir = self.key_light_dir();
        let ki = self.key_intensity.clamp(0.1, 3.0);
        let off = LightSpec {
            dir: [0.0, 0.0, 1.0],
            color: [0.0; 3],
            intensity: 0.0,
        };
        match self.light_preset {
            LightPreset::Headlight => LightRig {
                lights: [
                    LightSpec { dir: key_dir, color: [1.0, 1.0, 1.0], intensity: 1.35 * ki },
                    LightSpec { dir: [0.0, 0.0, 1.0], color: [0.95, 0.97, 1.0], intensity: 0.55 },
                    off,
                    off,
                ],
                ambient_sky: [0.95, 0.97, 1.0],
                ambient_ground: [0.75, 0.78, 0.82],
                ambient_strength: 0.36,
                env_strength: 0.55,
            },
            LightPreset::StudioThreePoint => LightRig {
                lights: [
                    // Warm key light
                    LightSpec { dir: key_dir, color: [1.0, 0.97, 0.92], intensity: 2.2 * ki },
                    // Cool fill light from opposite side
                    LightSpec {
                        dir: normalize3([-key_dir[0] * 0.9, 0.22, 0.75]),
                        color: [0.80, 0.88, 1.0],
                        intensity: 0.95,
                    },
                    // Crisp rim/back light
                    LightSpec {
                        dir: normalize3([0.25, 0.72, -0.65]),
                        color: [0.95, 0.98, 1.0],
                        intensity: 1.35,
                    },
                    // Subtle overhead bounce
                    LightSpec { dir: [0.0, 1.0, 0.2], color: [1.0, 1.0, 1.0], intensity: 0.35 },
                ],
                ambient_sky: [0.94, 0.96, 1.0],
                ambient_ground: [0.55, 0.58, 0.64],
                ambient_strength: 0.28,
                env_strength: 0.95,
            },
            LightPreset::SoftBox => LightRig {
                lights: [
                    LightSpec { dir: normalize3([key_dir[0] * 0.6, 0.75, 0.65]), color: [1.0, 0.99, 0.98], intensity: 1.75 * ki },
                    LightSpec { dir: normalize3([-0.55, 0.45, 0.70]), color: [0.94, 0.96, 1.0], intensity: 1.10 },
                    LightSpec { dir: normalize3([0.55, -0.30, 0.78]), color: [0.98, 0.96, 0.94], intensity: 0.75 },
                    off,
                ],
                ambient_sky: [0.98, 0.98, 1.0],
                ambient_ground: [0.82, 0.84, 0.88],
                ambient_strength: 0.40,
                env_strength: 0.85,
            },
            LightPreset::Sunlight => LightRig {
                lights: [
                    LightSpec { dir: key_dir, color: [1.0, 0.94, 0.84], intensity: 2.8 * ki },
                    LightSpec { dir: [0.0, 1.0, 0.15], color: [0.68, 0.82, 1.0], intensity: 0.55 },
                    LightSpec { dir: [0.0, -0.8, 0.6], color: [0.85, 0.80, 0.72], intensity: 0.25 },
                    off,
                ],
                ambient_sky: [0.72, 0.85, 1.0],
                ambient_ground: [0.48, 0.45, 0.40],
                ambient_strength: 0.22,
                env_strength: 0.80,
            },
            LightPreset::Overcast => LightRig {
                lights: [
                    LightSpec { dir: normalize3([0.0, 0.88, 0.48]), color: [0.96, 0.97, 1.0], intensity: 1.15 * ki },
                    LightSpec { dir: normalize3([-0.6, 0.5, 0.6]), color: [0.92, 0.95, 1.0], intensity: 0.70 },
                    LightSpec { dir: normalize3([0.6, 0.5, 0.6]), color: [0.92, 0.95, 1.0], intensity: 0.70 },
                    off,
                ],
                ambient_sky: [0.92, 0.95, 0.99],
                ambient_ground: [0.72, 0.74, 0.78],
                ambient_strength: 0.52,
                env_strength: 0.70,
            },
            LightPreset::RimBacklit => LightRig {
                lights: [
                    LightSpec { dir: key_dir, color: [0.95, 0.96, 1.0], intensity: 1.1 * ki },
                    LightSpec { dir: normalize3([-0.55, 0.55, -0.62]), color: [1.0, 0.92, 0.82], intensity: 2.4 },
                    LightSpec { dir: normalize3([0.55, 0.35, -0.75]), color: [0.72, 0.86, 1.0], intensity: 2.0 },
                    off,
                ],
                ambient_sky: [0.76, 0.82, 0.94],
                ambient_ground: [0.35, 0.38, 0.44],
                ambient_strength: 0.22,
                env_strength: 1.0,
            },
            LightPreset::Flat => LightRig {
                lights: [
                    LightSpec { dir: [0.0, 0.0, 1.0], color: [1.0, 1.0, 1.0], intensity: 0.45 * ki },
                    off,
                    off,
                    off,
                ],
                ambient_sky: [1.0, 1.0, 1.0],
                ambient_ground: [1.0, 1.0, 1.0],
                ambient_strength: 0.78,
                env_strength: 0.10,
            },
        }
    }
}

pub(super) fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if l > 1e-6 {
        [v[0] / l, v[1] / l, v[2] / l]
    } else {
        [0.0, 0.0, 1.0]
    }
}
