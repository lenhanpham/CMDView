//! Shared publication ray-tracing / path-tracing core (SAH BVH + multithreaded Rust CPU path tracer).

pub(crate) mod bvh;
pub(crate) mod cpu_tracer;

use crate::render::camera::Camera;
use crate::render::material::RenderSettings;

/// Publication export mode chosen by the user.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PubRenderMode {
    FastRaster,
    HqRaster,
    PathTraced,
}

impl PubRenderMode {
    pub(crate) const ALL: [PubRenderMode; 3] = [
        PubRenderMode::FastRaster,
        PubRenderMode::HqRaster,
        PubRenderMode::PathTraced,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            PubRenderMode::FastRaster => "Fast",
            PubRenderMode::HqRaster => "HQ Raster",
            PubRenderMode::PathTraced => "Path Traced",
        }
    }
}

/// Journal / presentation size presets for publication PNG export.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PubSizePreset {
    AutoDpi,
    SingleCol,
    OneHalfCol,
    DoubleCol,
    Slide16x9,
}

impl PubSizePreset {
    pub(crate) const ALL: [PubSizePreset; 5] = [
        PubSizePreset::AutoDpi,
        PubSizePreset::SingleCol,
        PubSizePreset::OneHalfCol,
        PubSizePreset::DoubleCol,
        PubSizePreset::Slide16x9,
    ];

    pub(crate) fn label(self) -> &'static str {
        match self {
            PubSizePreset::AutoDpi => "Auto (DPI)",
            PubSizePreset::SingleCol => "1-Col",
            PubSizePreset::OneHalfCol => "1.5-Col",
            PubSizePreset::DoubleCol => "2-Col",
            PubSizePreset::Slide16x9 => "Slide 16:9",
        }
    }
}

/// Configuration for one publication path-traced or HQ render.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PathTraceConfig {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) samples: u32,
    pub(crate) max_bounces: u32,
    pub(crate) transparent_bg: bool,
    pub(crate) dof_aperture: f32,
    pub(crate) dof_focus_dist: f32,
    pub(crate) camera: Camera,
    pub(crate) look: RenderSettings,
}
