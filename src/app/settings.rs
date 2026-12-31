//! Persistent user settings (`settings.ini`), CLI/environment overrides, and GPU crash marker.

use crate::chem::screening::ScreeningAccuracy;
use crate::platform;
use crate::render::material::{BackgroundStyle, LightPreset, MaterialPreset, QualityPreset, RenderSettings};
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// User-selected renderer mode (CLI > env > `settings.ini` > Auto).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum RendererPreference {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

impl RendererPreference {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "gpu" => Some(Self::Gpu),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// User-selected compute mode (CLI > env > `settings.ini` > Auto).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum ComputePreference {
    #[default]
    Auto,
    Gpu,
    Cpu,
}

impl ComputePreference {
    pub(crate) fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(Self::Auto),
            "gpu" => Some(Self::Gpu),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Gpu => "gpu",
            Self::Cpu => "cpu",
        }
    }
}

/// Parsed command-line options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct CliOptions {
    pub(crate) renderer: Option<RendererPreference>,
    #[allow(dead_code)]
    pub(crate) compute: Option<ComputePreference>,
    pub(crate) reset_gpu_compute: bool,
    pub(crate) file: Option<PathBuf>,
}

impl CliOptions {
    /// Parse `std::env::args_os()` (skipping argv[0]).
    pub(crate) fn parse_args<I: IntoIterator<Item = OsString>>(args: I) -> Self {
        let mut out = Self::default();
        let mut it = args.into_iter().skip(1);
        while let Some(arg) = it.next() {
            if let Some(s) = arg.to_str() {
                if s == "--cpu" {
                    out.renderer = Some(RendererPreference::Cpu);
                    continue;
                }
                if s == "--gpu" {
                    out.renderer = Some(RendererPreference::Gpu);
                    continue;
                }
                if let Some(val) = s.strip_prefix("--renderer=") {
                    if let Some(pref) = RendererPreference::parse(val) {
                        out.renderer = Some(pref);
                    }
                    continue;
                }
                if s == "--renderer" {
                    if let Some(next) = it.next() {
                        if let Some(pref) = next.to_str().and_then(RendererPreference::parse) {
                            out.renderer = Some(pref);
                        }
                    }
                    continue;
                }
                if let Some(val) = s.strip_prefix("--compute=") {
                    if let Some(pref) = ComputePreference::parse(val) {
                        out.compute = Some(pref);
                    }
                    continue;
                }
                if s == "--compute" {
                    if let Some(next) = it.next()
                        && let Some(pref) = next.to_str().and_then(ComputePreference::parse)
                    {
                        out.compute = Some(pref);
                    }
                    continue;
                }
                if s == "--reset-gpu-compute" {
                    out.reset_gpu_compute = true;
                    continue;
                }
                if s.starts_with("--") {
                    continue;
                }
            }
            if out.file.is_none() {
                out.file = Some(PathBuf::from(arg));
            }
        }
        out
    }
}

/// Persistent settings loaded from and saved to `settings.ini`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Settings {
    pub(crate) renderer: RendererPreference,
    pub(crate) compute: ComputePreference,
    pub(crate) cpu_threads: u16,
    pub(crate) screening: ScreeningAccuracy,
    pub(crate) quality: QualityPreset,
    pub(crate) light_preset: LightPreset,
    pub(crate) atom_material: MaterialPreset,
    pub(crate) bond_material: MaterialPreset,
    pub(crate) background_rgb: u32,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            renderer: RendererPreference::Auto,
            compute: ComputePreference::Auto,
            cpu_threads: 0,
            screening: ScreeningAccuracy::Standard,
            quality: QualityPreset::Balanced,
            light_preset: LightPreset::Headlight,
            atom_material: MaterialPreset::Plastic,
            bond_material: MaterialPreset::Plastic,
            background_rgb: 0xffffff,
        }
    }
}

impl Settings {
    pub(crate) fn parse_ini(text: &str) -> Self {
        let mut s = Self::default();
        for raw_line in text.lines() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') || line.starts_with(';') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                continue;
            };
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match key.as_str() {
                "renderer" => {
                    if let Some(p) = RendererPreference::parse(val) {
                        s.renderer = p;
                    }
                }
                "compute" => {
                    if let Some(c) = ComputePreference::parse(val) {
                        s.compute = c;
                    }
                }
                "cpu_threads" => {
                    if let Ok(n) = val.parse::<u16>() {
                        s.cpu_threads = n;
                    }
                }
                "screening" => {
                    if let Some(sc) = ScreeningAccuracy::parse(val) {
                        s.screening = sc;
                    }
                }
                "quality" => {
                    if let Some(q) = parse_quality(val) {
                        s.quality = q;
                    }
                }
                "lighting" => {
                    if let Some(l) = parse_light(val) {
                        s.light_preset = l;
                    }
                }
                "atom_material" => {
                    if let Some(m) = parse_material(val) {
                        s.atom_material = m;
                    }
                }
                "bond_material" => {
                    if let Some(m) = parse_material(val) {
                        s.bond_material = m;
                    }
                }
                "background" => {
                    let hex = val.trim_start_matches('#').trim_start_matches("0x");
                    if hex.len() == 6 {
                        if let Ok(rgb) = u32::from_str_radix(hex, 16) {
                            s.background_rgb = rgb & 0x00ff_ffff;
                        }
                    }
                }
                _ => {}
            }
        }
        s
    }

    pub(crate) fn to_ini(self) -> String {
        format!(
            "# CMDView user settings\n\
             renderer={}\n\
             compute={}\n\
             cpu_threads={}\n\
             screening={}\n\
             quality={}\n\
             lighting={}\n\
             atom_material={}\n\
             bond_material={}\n\
             background=#{:06x}\n",
            self.renderer.as_str(),
            self.compute.as_str(),
            self.cpu_threads,
            self.screening.as_str(),
            quality_str(self.quality),
            light_str(self.light_preset),
            material_str(self.atom_material),
            material_str(self.bond_material),
            self.background_rgb & 0x00ff_ffff,
        )
    }

    pub(crate) fn to_render_settings(self) -> RenderSettings {
        RenderSettings {
            atom_material: self.atom_material,
            bond_material: self.bond_material,
            light_preset: self.light_preset,
            quality: self.quality,
            background: BackgroundStyle::Solid(self.background_rgb),
            ..RenderSettings::default()
        }
    }

    pub(crate) fn path() -> Option<PathBuf> {
        platform::config_dir().map(|d| d.join("settings.ini"))
    }

    pub(crate) fn load() -> Self {
        let Some(p) = Self::path() else {
            return Self::default();
        };
        Self::load_from(&p)
    }

    pub(crate) fn load_from(path: &Path) -> Self {
        match std::fs::read_to_string(path) {
            Ok(text) => Self::parse_ini(&text),
            Err(_) => Self::default(),
        }
    }

    #[allow(dead_code)]
    pub(crate) fn save(self) {
        let Some(p) = Self::path() else {
            return;
        };
        let _ = self.save_to(&p);
    }

    #[allow(dead_code)]
    pub(crate) fn save_to(self, path: &Path) -> std::io::Result<()> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, self.to_ini())
    }
}

/// Resolve renderer preference with priority: CLI > `CMDVIEW_RENDERER` env > saved `settings.ini`.
pub(crate) fn resolve_renderer_preference(
    cli: Option<RendererPreference>,
    env_val: Option<&str>,
    saved: RendererPreference,
) -> RendererPreference {
    if let Some(c) = cli {
        return c;
    }
    if let Some(e) = env_val.and_then(RendererPreference::parse) {
        return e;
    }
    saved
}

pub(crate) fn env_renderer_override() -> Option<String> {
    std::env::var("CMDVIEW_RENDERER").ok()
}

/// Resolve compute preference with priority: CLI > `CMDVIEW_COMPUTE` env > saved `settings.ini`.
#[allow(dead_code)]
pub(crate) fn resolve_compute_preference(
    cli: Option<ComputePreference>,
    env: Option<String>,
    saved: ComputePreference,
) -> ComputePreference {
    if let Some(c) = cli {
        return c;
    }
    if let Some(e) = env.as_deref().and_then(ComputePreference::parse) {
        return e;
    }
    saved
}

#[allow(dead_code)]
pub(crate) fn env_compute_override() -> Option<String> {
    std::env::var("CMDVIEW_COMPUTE").ok()
}

pub(crate) fn available_cpu_threads() -> usize {
    std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
}

/// Resolve persisted `cpu_threads` (`0` = auto) against the available logical core count.
pub(crate) fn resolve_cpu_threads(setting: u16, available: usize) -> usize {
    crate::chem::orbital_eval::resolve_threads(setting as usize, available)
}

#[allow(dead_code)]
pub(crate) fn env_allow_software_gpu() -> bool {
    std::env::var("CMDVIEW_ALLOW_SOFTWARE_GPU")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

#[allow(dead_code)]
pub(crate) fn crash_marker_path() -> Option<PathBuf> {
    platform::config_dir().map(|d| d.join("gpu-init.lock"))
}

#[allow(dead_code)]
pub(crate) fn has_crash_marker() -> bool {
    crash_marker_path().is_some_and(|p| p.exists())
}

#[allow(dead_code)]
pub(crate) fn write_crash_marker() {
    if let Some(p) = crash_marker_path() {
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = std::fs::write(&p, "gpu-init-in-progress\n");
    }
}

#[allow(dead_code)]
pub(crate) fn clear_crash_marker() {
    if let Some(p) = crash_marker_path() {
        let _ = std::fs::remove_file(p);
    }
}

#[allow(dead_code)]
pub(crate) fn compute_marker_path() -> Option<PathBuf> {
    platform::config_dir().map(|d| d.join("compute-init.lock"))
}

#[allow(dead_code)]
pub(crate) fn has_compute_marker() -> bool {
    compute_marker_path().is_some_and(|p| p.exists())
}

#[allow(dead_code)]
pub(crate) fn write_compute_marker_at(path: &Path) {
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let _ = std::fs::write(path, "compute-init-in-progress\n");
}

#[allow(dead_code)]
pub(crate) fn write_compute_marker() {
    if let Some(p) = compute_marker_path() {
        write_compute_marker_at(&p);
    }
}

pub(crate) fn try_clear_compute_marker_at(path: &Path) -> Result<(), String> {
    match std::fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(format!(
            "Failed to remove GPU compute crash lock '{}': {e}",
            path.display()
        )),
    }
}

pub(crate) fn clear_compute_marker_at(path: &Path) {
    if let Err(msg) = try_clear_compute_marker_at(path) {
        platform::log_error(&msg);
    }
}

#[allow(dead_code)]
pub(crate) fn clear_compute_marker() {
    if let Some(p) = compute_marker_path() {
        clear_compute_marker_at(&p);
    }
}

pub(crate) fn reset_gpu_compute_at(path: Option<&Path>) -> Result<(), String> {
    let Some(p) = path else {
        return Ok(());
    };
    match try_clear_compute_marker_at(p) {
        Ok(()) => {
            platform::log_error("GPU compute crash marker cleared; GPU compute reset.");
            Ok(())
        }
        Err(msg) => {
            platform::log_error(&msg);
            Err(msg)
        }
    }
}

pub(crate) fn reset_gpu_compute() -> Result<(), String> {
    let path = compute_marker_path();
    reset_gpu_compute_at(path.as_deref())
}

fn quality_str(q: QualityPreset) -> &'static str {
    match q {
        QualityPreset::Performance => "performance",
        QualityPreset::Balanced => "balanced",
        QualityPreset::High => "high",
        QualityPreset::Ultra => "ultra",
    }
}

fn parse_quality(s: &str) -> Option<QualityPreset> {
    match s.trim().to_ascii_lowercase().as_str() {
        "performance" => Some(QualityPreset::Performance),
        "balanced" => Some(QualityPreset::Balanced),
        "high" => Some(QualityPreset::High),
        "ultra" => Some(QualityPreset::Ultra),
        _ => None,
    }
}

fn light_str(l: LightPreset) -> &'static str {
    match l {
        LightPreset::Headlight => "headlight",
        LightPreset::StudioThreePoint => "studio",
        LightPreset::SoftBox => "softbox",
        LightPreset::Sunlight => "sunlight",
        LightPreset::Overcast => "overcast",
        LightPreset::RimBacklit => "rim",
        LightPreset::Flat => "flat",
    }
}

fn parse_light(s: &str) -> Option<LightPreset> {
    match s.trim().to_ascii_lowercase().as_str() {
        "headlight" => Some(LightPreset::Headlight),
        "studio" | "studio_three_point" => Some(LightPreset::StudioThreePoint),
        "softbox" | "soft_box" => Some(LightPreset::SoftBox),
        "sunlight" => Some(LightPreset::Sunlight),
        "overcast" => Some(LightPreset::Overcast),
        "rim" | "rim_backlit" => Some(LightPreset::RimBacklit),
        "flat" => Some(LightPreset::Flat),
        _ => None,
    }
}

fn material_str(m: MaterialPreset) -> &'static str {
    match m {
        MaterialPreset::Plastic => "plastic",
        MaterialPreset::Matte => "matte",
        MaterialPreset::Rubber => "rubber",
        MaterialPreset::GlossyCandy => "glossy_candy",
        MaterialPreset::Ceramic => "ceramic",
        MaterialPreset::Metal => "metal",
        MaterialPreset::BrushedMetal => "brushed_metal",
        MaterialPreset::Chrome => "chrome",
        MaterialPreset::Gold => "gold",
        MaterialPreset::Copper => "copper",
        MaterialPreset::Silver => "silver",
        MaterialPreset::Glass => "glass",
        MaterialPreset::FrostedGlass => "frosted_glass",
        MaterialPreset::Wood => "wood",
        MaterialPreset::Marble => "marble",
        MaterialPreset::Velvet => "velvet",
        MaterialPreset::Pearl => "pearl",
        MaterialPreset::Toon => "toon",
        MaterialPreset::Flat => "flat",
    }
}

fn parse_material(s: &str) -> Option<MaterialPreset> {
    match s.trim().to_ascii_lowercase().as_str() {
        "plastic" => Some(MaterialPreset::Plastic),
        "matte" => Some(MaterialPreset::Matte),
        "rubber" => Some(MaterialPreset::Rubber),
        "glossy_candy" => Some(MaterialPreset::GlossyCandy),
        "ceramic" => Some(MaterialPreset::Ceramic),
        "metal" => Some(MaterialPreset::Metal),
        "brushed_metal" => Some(MaterialPreset::BrushedMetal),
        "chrome" => Some(MaterialPreset::Chrome),
        "gold" => Some(MaterialPreset::Gold),
        "copper" => Some(MaterialPreset::Copper),
        "silver" => Some(MaterialPreset::Silver),
        "glass" => Some(MaterialPreset::Glass),
        "frosted_glass" => Some(MaterialPreset::FrostedGlass),
        "wood" => Some(MaterialPreset::Wood),
        "marble" => Some(MaterialPreset::Marble),
        "velvet" => Some(MaterialPreset::Velvet),
        "pearl" => Some(MaterialPreset::Pearl),
        "toon" => Some(MaterialPreset::Toon),
        "flat" => Some(MaterialPreset::Flat),
        _ => None,
    }
}
