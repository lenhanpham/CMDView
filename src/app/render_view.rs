//! Dedicated `Render & Camera` subwindow (5 tabs: Renderer, Materials, Lighting, Effects, Camera).
//! Follows CMDView UI design rules: `SubWindow`, `ToolbarButton`, `TooltipSpec`, disabled states, keyboard focus.

use super::{App, MaterialScope, RenderDrag, RenderTab};
use crate::app::settings::{self, ComputePreference, RendererPreference};
use crate::chem::screening::ScreeningAccuracy;
use crate::render::camera::Projection;
use crate::render::material::{BackgroundStyle, LightPreset, MaterialPreset, QualityPreset, RenderSettings};
use crate::render::Canvas;
use crate::ui::{
    layout::Rect,
    px, rect,
    scrollbar::{ScrollbarGeometry, ScrollbarState, VerticalScrollbar},
    widgets::{draw_button_state, wrap_text_ui, ToolbarButton, TooltipSpec},
};

/// Logical action associated with a clickable button in the `Render` subwindow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RenderAction {
    Tab(RenderTab),
    SetRenderer(RendererPreference),
    SetQuality(QualityPreset),
    SaveDefaults,
    ResetDefaults,
    SetCompute(ComputePreference),
    StepCpuThreads(i16),
    SetCpuThreadsAuto,
    SetScreening(ScreeningAccuracy),
    ResetGpuCompute,
    SetMatScope(MaterialScope),
    ToggleAutoMetal,
    SetMaterial(MaterialPreset),
    SetLight(LightPreset),
    SetCameraFixedLights(bool),
    ApplySuggestedLighting,
    ResetLightingSliders,
    ToggleShadows,
    ToggleAo,
    ToggleOutlines,
    ToggleDepthCue,
    SetBackground(u8),
    SetProjection(bool), // false=Ortho, true=Persp
    ViewAxis(u8),        // 0=+X, 1=-X, 2=+Y, 3=-Y, 4=+Z, 5=-Z
    ViewCellAxis(usize), // 0=a, 1=b, 2=c
    ViewAlongBond,
    ViewNormalPlane,
    ViewBest,
    SetSaveSlotMode(bool),
    CameraSlot(usize),
}

pub(crate) struct RenderControl {
    pub(crate) rect: Rect,
    pub(crate) label: &'static str,
    pub(crate) active: bool,
    pub(crate) enabled: bool,
    pub(crate) tooltip: TooltipSpec<'static>,
    pub(crate) action: RenderAction,
}

pub(crate) struct RenderSlider {
    pub(crate) drag: RenderDrag,
    pub(crate) label: &'static str,
    pub(crate) track: Rect,
    pub(crate) min: f32,
    pub(crate) max: f32,
    pub(crate) value: f32,
    pub(crate) enabled: bool,
    pub(crate) value_text: String,
}

pub(crate) struct RenderLayout {
    pub(crate) controls: Vec<RenderControl>,
    pub(crate) paint_rects: Vec<Rect>,
    pub(crate) slider_paint_tracks: Vec<Rect>,
    pub(crate) sliders: Vec<RenderSlider>,
    pub(crate) content_y: i32,
    pub(crate) body_w: i32,
    pub(crate) view_top: i32,
    pub(crate) footer_div_y: i32,
    pub(crate) header_count: usize,
    pub(crate) footer_start: usize,
    pub(crate) scrollbar: Option<ScrollbarGeometry>,
}

struct ComputeSectionGeometry {
    section_heading_y: i32,
    status_card_rect: Rect,
    device_heading_y: i32,
    device_btn_y: i32,
    threads_heading_y: i32,
    threads_row_y: i32,
    readout_rect: Rect,
    screening_heading_y: i32,
    screening_btn_y: i32,
    reset_btn_y: i32,
}

fn compute_section_geometry(
    pad: i32,
    avail_w: i32,
    gap: i32,
    bh: i32,
    content_y: i32,
    scale: f32,
) -> ComputeSectionGeometry {
    let bw_step = px(44, scale);
    let bw_auto = px(76, scale);
    let readout_w = (avail_w - bw_step * 2 - bw_auto - gap * 3).max(px(80, scale));
    let threads_row_y = content_y + px(144, scale);
    ComputeSectionGeometry {
        section_heading_y: content_y + px(4, scale),
        status_card_rect: (pad, content_y + px(22, scale), avail_w, px(44, scale)),
        device_heading_y: content_y + px(76, scale),
        device_btn_y: content_y + px(94, scale),
        threads_heading_y: content_y + px(126, scale),
        threads_row_y,
        readout_rect: (pad + bw_step + gap, threads_row_y, readout_w, bh),
        screening_heading_y: content_y + px(176, scale),
        screening_btn_y: content_y + px(194, scale),
        reset_btn_y: content_y + px(228, scale),
    }
}

const BG_PRESETS: [(&str, BackgroundStyle, &str); 6] = [
    ("White", BackgroundStyle::Solid(0xffffff), "Clean white background for publications."),
    ("Light Gray", BackgroundStyle::Solid(0xf1f5f9), "Soft light neutral background."),
    ("Dark Slate", BackgroundStyle::Solid(0x0f172a), "Deep dark slate background for high contrast."),
    ("Black", BackgroundStyle::Solid(0x000000), "Pure black background."),
    (
        "Studio Grad",
        BackgroundStyle::VerticalGradient { top: 0xf8fafc, bottom: 0xcbd5e1 },
        "Vertical studio backdrop gradient (Tier A GPU).",
    ),
    (
        "Vignette",
        BackgroundStyle::RadialVignette { center: 0x334155, edge: 0x090d16 },
        "Dark radial studio vignette (Tier A GPU).",
    ),
];

// Leave room below the Lighting controls for the footer and its divider.
pub(crate) const SETTINGS_MIN_HEIGHT: u32 = 450;

impl App {
    pub(crate) fn set_render_tab(&mut self, tab: RenderTab) {
        if tab.is_visual() {
            self.render_win.last_visual_tab = tab;
        }
        if self.render_win.tab != tab {
            self.render_win.tab = tab;
            self.render_win.scroll_y = 0;
            self.render_win.scrollbar = ScrollbarState::default();
            self.render_win.win.btn_hover = None;
            self.render_win.win.btn_focus = None;
            self.render_win.win.tooltip.clear();
        }
    }

    pub(crate) fn open_appearance_settings(&mut self) {
        let target = self.render_win.last_visual_tab;
        if !self.render_win.want {
            self.set_render_tab(target);
            self.render_win.want = true;
        } else if !self.render_win.tab.is_visual() {
            self.set_render_tab(target);
        } else {
            self.render_win.want = false;
        }
        self.view.overlay_dirty = true;
    }

    pub(crate) fn open_compute_settings(&mut self) {
        if !self.render_win.want {
            self.set_render_tab(RenderTab::Compute);
            self.render_win.want = true;
        } else if self.render_win.tab != RenderTab::Compute {
            self.set_render_tab(RenderTab::Compute);
        } else {
            self.render_win.want = false;
        }
        self.view.overlay_dirty = true;
    }

    pub(crate) fn toggle_settings_window(&mut self) {
        self.render_win.want = !self.render_win.want;
        self.view.overlay_dirty = true;
    }

    pub(crate) fn cycle_quality_preset(&mut self) {
        self.render_settings.quality = self.render_settings.quality.next();
        self.view.gpu_slow_frames = 0;
        self.view.gpu_interactive_1x = false;
        self.reset_gpu_refinement();
        self.message = format!("Render quality: {}", self.render_settings.quality.label());
        self.view.overlay_dirty = true;
    }

    pub(crate) fn render_layout(&self, w: i32, h: i32, scale: f32) -> RenderLayout {
        let mut controls = Vec::with_capacity(32);
        let mut sliders = Vec::new();
        let pad = px(12, scale);
        let gap = px(6, scale);
        let bh = px(22, scale);
        let avail_w = (w - pad * 2).max(px(240, scale));

        // 1. Top 6 tabs (all visible across Appearance, Compute, and unified Settings entry points)
        let tabs: [(RenderTab, &str, &str, &str); 6] = [
            (RenderTab::Renderer, "Renderer", "1", "Switch GPU/CPU rendering backend and real-time quality tier."),
            (RenderTab::Materials, "Materials", "2", "Choose physically based materials for atoms and bonds."),
            (RenderTab::Lighting, "Lighting", "3", "Select studio light rigs, direction, intensity, and exposure."),
            (RenderTab::Effects, "Effects", "4", "Configure soft shadows, SSAO, outlines, depth cue, and background."),
            (RenderTab::Camera, "Camera", "5", "Projection mode, axis views, crystal/bond alignment, and saved slots."),
            (RenderTab::Compute, "Compute", "6", "Configure GPU/CPU volumetric compute device, CPU threads, and screening accuracy."),
        ];
        let tab_w = (avail_w - gap * 5) / 6;
        let tab_y = pad;
        for (i, &(tab, label, sc, desc)) in tabs.iter().enumerate() {
            let x = pad + i as i32 * (tab_w + gap);
            controls.push(RenderControl {
                rect: (x, tab_y, tab_w, bh),
                label,
                active: self.render_win.tab == tab,
                enabled: true,
                tooltip: TooltipSpec { title: label, shortcut: sc, desc },
                action: RenderAction::Tab(tab),
            });
        }

        let header_count = controls.len();
        let mut paint_rects: Vec<Rect> = controls.iter().map(|c| c.rect).collect();
        let sep_y = tab_y + bh + px(8, scale);
        let base_content_y = tab_y + bh + px(14, scale);
        let footer_y = (h - pad - bh).max(sep_y + px(28, scale));
        let footer_div_y = footer_y - px(10, scale);
        let view_top = sep_y + 1;
        let view_bot = footer_div_y.max(view_top);
        let is_gpu = self.backend.is_gpu();
        let is_tier_a = self.backend.is_tier_a();
        let gpu_compiled = cfg!(feature = "gpu");

        let build_body = |avail_w: i32| -> (Vec<RenderControl>, Vec<RenderSlider>) {
            let mut controls = Vec::with_capacity(28);
            let mut sliders = Vec::new();
            let content_y = base_content_y;

            match self.render_win.tab {
            RenderTab::Renderer => {
                // Status card takes 68*scale px
                let mut y = content_y + px(82, scale);
                // Renderer Mode buttons (3 cols)
                let bw3 = (avail_w - gap * 2) / 3;
                let modes: [(RendererPreference, &str, bool, &str); 3] = [
                    (
                        RendererPreference::Auto,
                        "Auto",
                        true,
                        "Automatically use hardware GPU when available, or CPU on VPS/remote/headless.",
                    ),
                    (
                        RendererPreference::Gpu,
                        "GPU",
                        gpu_compiled,
                        if gpu_compiled {
                            "Force GPU rendering (re-probes adapter and clears any prior crash lock)."
                        } else {
                            "Binary was compiled without the `gpu` feature."
                        },
                    ),
                    (
                        RendererPreference::Cpu,
                        "CPU",
                        true,
                        "Force pure-CPU software renderer (zero GPU driver dependencies).",
                    ),
                ];
                for (i, &(pref, label, enabled, desc)) in modes.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw3 + gap), y, bw3, bh),
                        label,
                        active: self.renderer_pref == pref,
                        enabled,
                        tooltip: TooltipSpec { title: label, shortcut: "", desc },
                        action: RenderAction::SetRenderer(pref),
                    });
                }

                y += bh + px(30, scale);
                // Quality Preset buttons (4 cols)
                let bw4 = (avail_w - gap * 3) / 4;
                let q_descs = [
                    "Fastest interactive frame rate (shadows and idle refinement disabled).",
                    "2K shadows + 16x idle progressive anti-aliasing.",
                    "4K shadows + 64x idle progressive anti-aliasing.",
                    "4K shadows + 256x idle progressive anti-aliasing.",
                ];
                for (i, &q) in QualityPreset::ALL.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw4 + gap), y, bw4, bh),
                        label: q.label(),
                        active: self.render_settings.quality == q,
                        enabled: true,
                        tooltip: TooltipSpec {
                            title: q.label(),
                            shortcut: "Q",
                            desc: q_descs[i],
                        },
                        action: RenderAction::SetQuality(q),
                    });
                }

            }

            RenderTab::Compute => {
                let bw3 = (avail_w - gap * 2) / 3;
                let cs = compute_section_geometry(pad, avail_w, gap, bh, content_y, scale);
                let compute_modes: [(ComputePreference, &str, bool); 3] = [
                    (ComputePreference::Auto, "Auto (CPU + GPU)", true),
                    (ComputePreference::Gpu, "GPU", gpu_compiled),
                    (ComputePreference::Cpu, "CPU", true),
                ];
                let compute_tip = || TooltipSpec {
                    title: "Compute device",
                    shortcut: "",
                    desc: "Where surface fields (ESP, densities, orbitals) are calculated. Auto uses a hardware GPU when available.",
                };
                for (i, &(pref, label, enabled)) in compute_modes.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw3 + gap), cs.device_btn_y, bw3, bh),
                        label,
                        active: self.compute_pref == pref,
                        enabled,
                        tooltip: compute_tip(),
                        action: RenderAction::SetCompute(pref),
                    });
                }

                let avail_threads = settings::available_cpu_threads().clamp(1, u16::MAX as usize) as u16;
                let bw_step = px(44, scale);
                let bw_auto = px(76, scale);
                let threads_tip = || TooltipSpec {
                    title: "CPU threads",
                    shortcut: "",
                    desc: "Maximum CPU threads used when calculating on the CPU. Auto uses half of available CPUs so other tasks stay responsive.",
                };
                controls.push(RenderControl {
                    rect: (pad, cs.threads_row_y, bw_step, bh),
                    label: "-",
                    active: false,
                    enabled: self.settings.cpu_threads > 0,
                    tooltip: threads_tip(),
                    action: RenderAction::StepCpuThreads(-1),
                });
                let plus_x = cs.readout_rect.0 + cs.readout_rect.2 + gap;
                controls.push(RenderControl {
                    rect: (plus_x, cs.threads_row_y, bw_step, bh),
                    label: "+",
                    active: false,
                    enabled: self.settings.cpu_threads < avail_threads,
                    tooltip: threads_tip(),
                    action: RenderAction::StepCpuThreads(1),
                });
                controls.push(RenderControl {
                    rect: (plus_x + bw_step + gap, cs.threads_row_y, bw_auto, bh),
                    label: "Auto",
                    active: self.settings.cpu_threads == 0,
                    enabled: true,
                    tooltip: threads_tip(),
                    action: RenderAction::SetCpuThreadsAuto,
                });

                let screening_modes: [(ScreeningAccuracy, &str); 3] = [
                    (ScreeningAccuracy::Exact, "Exact"),
                    (ScreeningAccuracy::Standard, "Standard"),
                    (ScreeningAccuracy::Fast, "Fast"),
                ];
                let screening_tip = || TooltipSpec {
                    title: "Screening accuracy",
                    shortcut: "",
                    desc: "Controls how aggressively negligible contributions are skipped. Exact skips only exact zeros; Fast is quickest within the validation tolerance.",
                };
                for (i, &(acc, label)) in screening_modes.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw3 + gap), cs.screening_btn_y, bw3, bh),
                        label,
                        active: self.settings.screening == acc,
                        enabled: true,
                        tooltip: screening_tip(),
                        action: RenderAction::SetScreening(acc),
                    });
                }

                let lock_exists = self.compute_lock_exists();
                controls.push(RenderControl {
                    rect: (pad, cs.reset_btn_y, avail_w, bh),
                    label: "Reset GPU compute",
                    active: false,
                    enabled: lock_exists,
                    tooltip: TooltipSpec {
                        title: "Reset GPU compute",
                        shortcut: "",
                        desc: "Clears the record of a previous GPU compute crash so the GPU is tried again.",
                    },
                    action: RenderAction::ResetGpuCompute,
                });
            }

            RenderTab::Materials => {
                let mut y = content_y + px(22, scale);
                let bw4 = (avail_w - gap * 3) / 4;
                let scopes = [
                    (MaterialScope::All, "All", "Apply selected material to both atoms and bonds."),
                    (MaterialScope::Atoms, "Atoms", "Apply selected material to atoms only."),
                    (MaterialScope::Bonds, "Bonds", "Apply selected material to bonds only."),
                ];
                for (i, &(sc, label, desc)) in scopes.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw4 + gap), y, bw4, bh),
                        label,
                        active: self.render_win.mat_scope == sc,
                        enabled: true,
                        tooltip: TooltipSpec { title: label, shortcut: "", desc },
                        action: RenderAction::SetMatScope(sc),
                    });
                }
                controls.push(RenderControl {
                    rect: (pad + 3 * (bw4 + gap), y, bw4, bh),
                    label: "Auto-Metal",
                    active: self.render_settings.metal_elements_auto,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Auto-metal elements",
                        shortcut: "",
                        desc: "Automatically render metallic elements with metallic PBR shading.",
                    },
                    action: RenderAction::ToggleAutoMetal,
                });

                y += bh + px(28, scale);
                let cols = 4i32;
                let cell_w = (avail_w - gap * (cols - 1)) / cols;
                let active_mat = match self.render_win.mat_scope {
                    MaterialScope::Bonds => self.render_settings.bond_material,
                    MaterialScope::All | MaterialScope::Atoms => self.render_settings.atom_material,
                };
                for (idx, &preset) in MaterialPreset::ALL.iter().enumerate() {
                    let col = (idx as i32) % cols;
                    let row = (idx as i32) / cols;
                    let rx = pad + col * (cell_w + gap);
                    let ry = y + row * (bh + gap);
                    controls.push(RenderControl {
                        rect: (rx, ry, cell_w, bh),
                        label: preset.label(),
                        active: active_mat == preset,
                        enabled: true,
                        tooltip: TooltipSpec {
                            title: preset.label(),
                            shortcut: "",
                            desc: material_desc(preset),
                        },
                        action: RenderAction::SetMaterial(preset),
                    });
                }
            }

            RenderTab::Lighting => {
                let mut y = content_y + px(22, scale);
                let cols = 4i32;
                let cell_w = (avail_w - gap * (cols - 1)) / cols;
                for (idx, &lp) in LightPreset::ALL.iter().enumerate() {
                    let col = (idx as i32) % cols;
                    let row = (idx as i32) / cols;
                    controls.push(RenderControl {
                        rect: (pad + col * (cell_w + gap), y + row * (bh + gap), cell_w, bh),
                        label: lp.label(),
                        active: self.render_settings.light_preset == lp,
                        enabled: true,
                        tooltip: TooltipSpec {
                            title: lp.label(),
                            shortcut: "",
                            desc: light_desc(lp),
                        },
                        action: RenderAction::SetLight(lp),
                    });
                }
                y += 2 * (bh + gap) + px(22, scale);

                let bw2 = (avail_w - gap) / 2;
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Camera-Fixed Lights",
                    active: self.render_settings.camera_fixed_lights,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Camera-fixed lighting",
                        shortcut: "",
                        desc: "Keep key/fill/rim lights attached to the viewer while rotating.",
                    },
                    action: RenderAction::SetCameraFixedLights(true),
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Scene-Fixed Lights",
                    active: !self.render_settings.camera_fixed_lights,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Scene-fixed lighting",
                        shortcut: "",
                        desc: "Fix light directions in world coordinates so rotation reveals shaded sides.",
                    },
                    action: RenderAction::SetCameraFixedLights(false),
                });

                y += bh + px(28, scale);
                let slider_specs = [
                    (
                        RenderDrag::KeyAzimuth,
                        "Key Azimuth",
                        -180.0,
                        180.0,
                        self.render_settings.key_azimuth_deg,
                        format!("{:.0} deg", self.render_settings.key_azimuth_deg),
                    ),
                    (
                        RenderDrag::KeyElevation,
                        "Key Elevation",
                        -80.0,
                        80.0,
                        self.render_settings.key_elevation_deg,
                        format!("{:.0} deg", self.render_settings.key_elevation_deg),
                    ),
                    (
                        RenderDrag::KeyIntensity,
                        "Key Intensity",
                        0.2,
                        2.5,
                        self.render_settings.key_intensity,
                        format!("{:.2}x", self.render_settings.key_intensity),
                    ),
                    (
                        RenderDrag::Exposure,
                        "Exposure",
                        0.4,
                        2.2,
                        self.render_settings.exposure,
                        format!("{:.2}x", self.render_settings.exposure),
                    ),
                ];
                let track_h = px(18, scale);
                let row_step = px(40, scale);
                for (i, (drag, label, min, max, value, value_text)) in slider_specs.into_iter().enumerate() {
                    let sy = y + i as i32 * row_step;
                    sliders.push(RenderSlider {
                        drag,
                        label,
                        track: (pad, sy + px(16, scale), avail_w, track_h),
                        min,
                        max,
                        value,
                        enabled: is_gpu,
                        value_text,
                    });
                }

                y += 4 * row_step + px(14, scale);
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Best Suggestion",
                    active: false,
                    enabled: is_gpu,
                    tooltip: TooltipSpec {
                        title: "Apply suggested lighting",
                        shortcut: "",
                        desc: if is_gpu {
                            "Apply curated azimuth, elevation, intensity, and exposure for the active light preset."
                        } else {
                            "Requires GPU renderer."
                        },
                    },
                    action: RenderAction::ApplySuggestedLighting,
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Reset Sliders",
                    active: false,
                    enabled: is_gpu,
                    tooltip: TooltipSpec {
                        title: "Reset lighting sliders",
                        shortcut: "",
                        desc: if is_gpu {
                            "Restore default azimuth (-32 deg), elevation (32 deg), intensity (1.0x), and exposure (1.0x)."
                        } else {
                            "Requires GPU renderer."
                        },
                    },
                    action: RenderAction::ResetLightingSliders,
                });
            }

            RenderTab::Effects => {
                let mut y = content_y + px(22, scale);
                let bw2 = (avail_w - gap) / 2;
                let sh_enabled = is_gpu && self.render_settings.quality != QualityPreset::Performance;
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Soft Shadows",
                    active: self.render_settings.shadows,
                    enabled: sh_enabled,
                    tooltip: TooltipSpec {
                        title: "Key-light soft shadows",
                        shortcut: "",
                        desc: if sh_enabled {
                            "Cast rotated-Poisson PCF soft shadows across atoms and bonds."
                        } else if !is_gpu {
                            "Requires GPU renderer."
                        } else {
                            "Disabled in Performance quality tier; choose Balanced or higher."
                        },
                    },
                    action: RenderAction::ToggleShadows,
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Ambient Occlusion",
                    active: self.render_settings.ambient_occlusion,
                    enabled: is_tier_a,
                    tooltip: TooltipSpec {
                        title: "Screen-space ambient occlusion",
                        shortcut: "",
                        desc: if is_tier_a {
                            "Darken molecular pockets and crevices with 12-tap depth SSAO."
                        } else {
                            "Requires Tier A GPU renderer."
                        },
                    },
                    action: RenderAction::ToggleAo,
                });

                y += bh + gap;
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Scene Outlines",
                    active: self.render_settings.outlines,
                    enabled: is_tier_a,
                    tooltip: TooltipSpec {
                        title: "Silhouette outlines",
                        shortcut: "",
                        desc: if is_tier_a {
                            "Draw clean depth-discontinuity outlines around atoms and bonds."
                        } else {
                            "Requires Tier A GPU renderer."
                        },
                    },
                    action: RenderAction::ToggleOutlines,
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Depth Cue (Fog)",
                    active: self.render_settings.depth_cue,
                    enabled: is_tier_a,
                    tooltip: TooltipSpec {
                        title: "Atmospheric depth cue",
                        shortcut: "",
                        desc: if is_tier_a {
                            "Fade distant atoms toward the background color for clearer 3D depth."
                        } else {
                            "Requires Tier A GPU renderer."
                        },
                    },
                    action: RenderAction::ToggleDepthCue,
                });

                y += bh + px(22, scale);
                let track_h = px(18, scale);
                let row_step = px(40, scale);
                let fx_sliders = [
                    (
                        RenderDrag::ShadowSoftness,
                        "Shadow Softness",
                        0.0,
                        1.0,
                        self.render_settings.shadow_softness,
                        sh_enabled && self.render_settings.shadows,
                        format!("{:.0}%", self.render_settings.shadow_softness * 100.0),
                    ),
                    (
                        RenderDrag::OutlineWidth,
                        "Outline Width",
                        0.5,
                        4.0,
                        self.render_settings.outline_width,
                        is_tier_a && self.render_settings.outlines,
                        format!("{:.1} px", self.render_settings.outline_width),
                    ),
                    (
                        RenderDrag::DepthCueStrength,
                        "Depth Cue Strength",
                        0.0,
                        1.0,
                        self.render_settings.depth_cue_strength,
                        is_tier_a && self.render_settings.depth_cue,
                        format!("{:.0}%", self.render_settings.depth_cue_strength * 100.0),
                    ),
                ];
                for (i, (drag, label, min, max, value, enabled, value_text)) in fx_sliders.into_iter().enumerate() {
                    let sy = y + i as i32 * row_step;
                    sliders.push(RenderSlider {
                        drag,
                        label,
                        track: (pad, sy + px(16, scale), avail_w, track_h),
                        min,
                        max,
                        value,
                        enabled,
                        value_text,
                    });
                }

                y += 3 * row_step + px(22, scale);
                let bw3 = (avail_w - gap * 2) / 3;
                for (idx, &(label, style, desc)) in BG_PRESETS.iter().enumerate() {
                    let col = (idx as i32) % 3;
                    let row = (idx as i32) / 3;
                    let needs_tier_a = !matches!(style, BackgroundStyle::Solid(_));
                    let enabled = !needs_tier_a || is_tier_a;
                    controls.push(RenderControl {
                        rect: (pad + col * (bw3 + gap), y + row * (bh + gap), bw3, bh),
                        label,
                        active: self.render_settings.background == style,
                        enabled,
                        tooltip: TooltipSpec { title: label, shortcut: "", desc },
                        action: RenderAction::SetBackground(idx as u8),
                    });
                }
            }

            RenderTab::Camera => {
                let mut y = content_y + px(22, scale);
                let bw2 = (avail_w - gap) / 2;
                let is_persp = matches!(self.view.projection, Projection::Perspective { .. });
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Orthographic",
                    active: !is_persp,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Orthographic projection",
                        shortcut: "C",
                        desc: "Parallel projection preserving true bond lengths without foreshortening.",
                    },
                    action: RenderAction::SetProjection(false),
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Perspective",
                    active: is_persp,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Perspective projection",
                        shortcut: "C",
                        desc: "Natural depth foreshortening with adjustable vertical field of view.",
                    },
                    action: RenderAction::SetProjection(true),
                });

                y += bh + px(12, scale);
                sliders.push(RenderSlider {
                    drag: RenderDrag::PerspFov,
                    label: "Perspective FOV",
                    track: (pad, y + px(16, scale), avail_w, px(18, scale)),
                    min: 15.0,
                    max: 75.0,
                    value: self.view.persp_fov_deg,
                    enabled: is_persp,
                    value_text: format!("{:.0} deg", self.view.persp_fov_deg),
                });

                y += px(62, scale);
                let bw6 = (avail_w - gap * 5) / 6;
                let axes = [
                    ("+X", "X", "View along the +X axis."),
                    ("-X", "Shift+X", "View along the -X axis."),
                    ("+Y", "Y", "View along the +Y axis."),
                    ("-Y", "Shift+Y", "View along the -Y axis."),
                    ("+Z", "Z", "View along the +Z axis."),
                    ("-Z", "Shift+Z", "View along the -Z axis."),
                ];
                for (i, &(label, sc, desc)) in axes.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw6 + gap), y, bw6, bh),
                        label,
                        active: false,
                        enabled: true,
                        tooltip: TooltipSpec { title: label, shortcut: sc, desc },
                        action: RenderAction::ViewAxis(i as u8),
                    });
                }

                y += bh + px(28, scale);
                let bw3 = (avail_w - gap * 2) / 3;
                let has_cell = self.mol.cell.is_some();
                let cell_btns = [
                    (0usize, "Along a", "View down crystallographic axis a."),
                    (1usize, "Along b", "View down crystallographic axis b."),
                    (2usize, "Along c", "View down crystallographic axis c."),
                ];
                for (i, &(axis_i, label, desc)) in cell_btns.iter().enumerate() {
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw3 + gap), y, bw3, bh),
                        label,
                        active: false,
                        enabled: has_cell,
                        tooltip: TooltipSpec {
                            title: label,
                            shortcut: "",
                            desc: if has_cell { desc } else { "Open a periodic crystal file first." },
                        },
                        action: RenderAction::ViewCellAxis(axis_i),
                    });
                }

                y += bh + gap;
                let has_bond = self.input.pick.len() >= 2;
                let has_plane = self.input.pick.len() >= 3;
                let has_atoms = !self.mol.atoms.is_empty();
                controls.push(RenderControl {
                    rect: (pad, y, bw3, bh),
                    label: "Along Bond",
                    active: false,
                    enabled: has_bond,
                    tooltip: TooltipSpec {
                        title: "Newman bond view",
                        shortcut: "",
                        desc: if has_bond {
                            "Look straight down the vector between the first two picked atoms."
                        } else {
                            "Pick at least 2 atoms in the 3D view first."
                        },
                    },
                    action: RenderAction::ViewAlongBond,
                });
                controls.push(RenderControl {
                    rect: (pad + bw3 + gap, y, bw3, bh),
                    label: "Normal to Plane",
                    active: false,
                    enabled: has_plane,
                    tooltip: TooltipSpec {
                        title: "Plane normal view",
                        shortcut: "",
                        desc: if has_plane {
                            "Orient camera perpendicular to the plane of the first 3 picked atoms."
                        } else {
                            "Pick at least 3 atoms in the 3D view first."
                        },
                    },
                    action: RenderAction::ViewNormalPlane,
                });
                controls.push(RenderControl {
                    rect: (pad + 2 * (bw3 + gap), y, bw3, bh),
                    label: "Best View",
                    active: false,
                    enabled: has_atoms,
                    tooltip: TooltipSpec {
                        title: "Best molecular view",
                        shortcut: "",
                        desc: if has_atoms {
                            "Align widest molecular extent horizontally and thinnest depth along Z."
                        } else {
                            "Open a structure file first."
                        },
                    },
                    action: RenderAction::ViewBest,
                });

                y += bh + px(28, scale);
                controls.push(RenderControl {
                    rect: (pad, y, bw2, bh),
                    label: "Recall Slot",
                    active: !self.render_win.save_slot_mode,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Recall saved view",
                        shortcut: "",
                        desc: "Click a slot 1-9 below to smoothly transition to a saved camera.",
                    },
                    action: RenderAction::SetSaveSlotMode(false),
                });
                controls.push(RenderControl {
                    rect: (pad + bw2 + gap, y, bw2, bh),
                    label: "Save to Slot",
                    active: self.render_win.save_slot_mode,
                    enabled: true,
                    tooltip: TooltipSpec {
                        title: "Save current view",
                        shortcut: "",
                        desc: "Click a slot 1-9 below to store the current rotation, zoom, and pan.",
                    },
                    action: RenderAction::SetSaveSlotMode(true),
                });

                y += bh + gap;
                let bw9 = (avail_w - gap * 8) / 9;
                const SLOT_LABELS: [&str; 9] = ["1", "2", "3", "4", "5", "6", "7", "8", "9"];
                for (i, &lbl) in SLOT_LABELS.iter().enumerate() {
                    let occupied = self.view.saved_views[i].is_some();
                    let enabled = self.render_win.save_slot_mode || occupied;
                    controls.push(RenderControl {
                        rect: (pad + i as i32 * (bw9 + gap), y, bw9, bh),
                        label: lbl,
                        active: occupied && !self.render_win.save_slot_mode,
                        enabled,
                        tooltip: TooltipSpec {
                            title: if self.render_win.save_slot_mode { "Save camera slot" } else { "Recall camera slot" },
                            shortcut: "",
                            desc: if self.render_win.save_slot_mode {
                                "Store the current camera view in this slot."
                            } else if occupied {
                                "Smoothly transition to this saved camera view."
                            } else {
                                "Empty slot — switch to Save to Slot first."
                            },
                        },
                        action: RenderAction::CameraSlot(i),
                    });
                }
            }
            }
            (controls, sliders)
        };

        let (mut body_ctrls, mut raw_sliders) = build_body(avail_w);
        let mut raw_max_y = base_content_y + px(60, scale);
        for c in &body_ctrls {
            raw_max_y = raw_max_y.max(c.rect.1 + c.rect.3);
        }
        for s in &raw_sliders {
            raw_max_y = raw_max_y.max(s.track.1 + s.track.3);
        }
        if self.render_win.tab == RenderTab::Materials && !is_gpu {
            raw_max_y += px(24, scale);
        }
        let content_end = raw_max_y + px(8, scale);

        let (body_w, scroll_px, scrollbar) = if content_end > view_bot {
            let sb_w = px(10, scale).max(8);
            let bw = (avail_w - sb_w - px(4, scale)).max(px(180, scale));
            (body_ctrls, raw_sliders) = build_body(bw);
            let view_h = (view_bot - view_top).max(1) as usize;
            let total_h = (content_end - view_top).max(1) as usize;
            let max_scroll = total_h.saturating_sub(view_h);
            let clamped_scroll = self.render_win.scroll_y.min(max_scroll);
            let sb = VerticalScrollbar::layout(
                w - pad - sb_w,
                view_top + px(4, scale),
                sb_w,
                (view_bot - view_top - px(8, scale)).max(px(24, scale)),
                scale,
                total_h,
                view_h,
                clamped_scroll,
            );
            (bw, clamped_scroll as i32, sb)
        } else {
            (avail_w, 0, None)
        };

        for mut c in body_ctrls {
            let unclipped = (c.rect.0, c.rect.1 - scroll_px, c.rect.2, c.rect.3);
            let y0 = unclipped.1.max(view_top);
            let y1 = (unclipped.1 + unclipped.3).min(view_bot);
            if y1 > y0 {
                c.rect = (unclipped.0, y0, unclipped.2, y1 - y0);
                controls.push(c);
                paint_rects.push(unclipped);
            }
        }

        let mut slider_paint_tracks = Vec::with_capacity(raw_sliders.len());
        for mut s in raw_sliders {
            let unclipped = (s.track.0, s.track.1 - scroll_px, s.track.2, s.track.3);
            let y0 = unclipped.1.max(view_top);
            let y1 = (unclipped.1 + unclipped.3).min(view_bot);
            if y1 > y0 {
                s.track = (unclipped.0, y0, unclipped.2, y1 - y0);
                sliders.push(s);
                slider_paint_tracks.push(unclipped);
            }
        }

        // Persistent global footer bar across all 6 tabs (never overlaps scrollable body region)
        let footer_start = controls.len();
        let bw2 = (avail_w - gap) / 2;
        let save_rect = (pad, footer_y, bw2, bh);
        controls.push(RenderControl {
            rect: save_rect,
            label: "Save as Defaults",
            active: false,
            enabled: true,
            tooltip: TooltipSpec {
                title: "Save settings",
                shortcut: "",
                desc: "Persist renderer, compute, quality, lighting, materials, and background to settings.ini.",
            },
            action: RenderAction::SaveDefaults,
        });
        paint_rects.push(save_rect);
        let reset_rect = (pad + bw2 + gap, footer_y, bw2, bh);
        controls.push(RenderControl {
            rect: reset_rect,
            label: "Reset Defaults",
            active: false,
            enabled: true,
            tooltip: TooltipSpec {
                title: "Reset render settings",
                shortcut: "",
                desc: "Restore default Headlight lighting, Plastic material, and white background.",
            },
            action: RenderAction::ResetDefaults,
        });
        paint_rects.push(reset_rect);

        RenderLayout {
            controls,
            paint_rects,
            slider_paint_tracks,
            sliders,
            content_y: base_content_y - scroll_px,
            body_w,
            view_top,
            footer_div_y,
            header_count,
            footer_start,
            scrollbar,
        }
    }

    pub(crate) fn render_toolbar_buttons<'a>(layout: &'a RenderLayout) -> Vec<ToolbarButton<'a>> {
        layout
            .controls
            .iter()
            .map(|c| ToolbarButton {
                rect: c.rect,
                label: c.label,
                active: c.active,
                enabled: c.enabled,
                tooltip: TooltipSpec {
                    title: c.tooltip.title,
                    shortcut: c.tooltip.shortcut,
                    desc: c.tooltip.desc,
                },
            })
            .collect()
    }

    pub(crate) fn trigger_render_action(&mut self, action: RenderAction) -> bool {
        match action {
            RenderAction::Tab(tab) => {
                self.set_render_tab(tab);
            }
            RenderAction::SetRenderer(pref) => {
                self.apply_renderer_preference(pref);
            }
            RenderAction::SetQuality(q) => {
                self.render_settings.quality = q;
                self.view.gpu_slow_frames = 0;
                self.view.gpu_interactive_1x = false;
                self.reset_gpu_refinement();
                self.message = format!("Render quality: {}", q.label());
            }
            RenderAction::SaveDefaults => {
                self.save_current_settings();
            }
            RenderAction::ResetDefaults => {
                self.render_settings = RenderSettings::default();
                self.view.gpu_slow_frames = 0;
                self.view.gpu_interactive_1x = false;
                self.bump_style_rev();
                self.reset_gpu_refinement();
                self.message = "Restored default render settings".into();
            }
            RenderAction::SetCompute(pref) => {
                self.compute_pref = pref;
                self.settings.compute = pref;
                self.persist_settings();
                self.refresh_compute_source();
                self.message = format!("Compute device: {}", pref.as_str().to_ascii_uppercase());
            }
            RenderAction::StepCpuThreads(delta) => {
                let avail = settings::available_cpu_threads().clamp(1, u16::MAX as usize) as u16;
                let cur = self.settings.cpu_threads;
                let next = if delta > 0 {
                    if cur >= avail {
                        cur
                    } else {
                        cur.saturating_add(1).min(avail)
                    }
                } else {
                    cur.min(avail).saturating_sub(1)
                };
                if next != cur {
                    self.settings.cpu_threads = next;
                    self.persist_settings();
                    self.refresh_compute_source();
                    let resolved = settings::resolve_cpu_threads(next, avail as usize);
                    self.message = if next == 0 {
                        format!("CPU threads: Auto ({resolved})")
                    } else {
                        format!("CPU threads: {next}")
                    };
                }
            }
            RenderAction::SetCpuThreadsAuto => {
                self.settings.cpu_threads = 0;
                self.persist_settings();
                self.refresh_compute_source();
                let resolved = settings::resolve_cpu_threads(0, settings::available_cpu_threads());
                self.message = format!("CPU threads: Auto ({resolved})");
            }
            RenderAction::SetScreening(acc) => {
                self.settings.screening = acc;
                self.persist_settings();
                self.refresh_compute_source();
                self.message = format!("Screening accuracy: {}", acc.as_str());
            }
            RenderAction::ResetGpuCompute => {
                self.reset_gpu_compute_action();
            }
            RenderAction::SetMatScope(sc) => {
                self.render_win.mat_scope = sc;
            }
            RenderAction::ToggleAutoMetal => {
                self.render_settings.metal_elements_auto = !self.render_settings.metal_elements_auto;
                self.bump_style_rev();
                self.reset_gpu_refinement();
            }
            RenderAction::SetMaterial(preset) => {
                match self.render_win.mat_scope {
                    MaterialScope::All => {
                        self.render_settings.atom_material = preset;
                        self.render_settings.bond_material = preset;
                    }
                    MaterialScope::Atoms => {
                        self.render_settings.atom_material = preset;
                    }
                    MaterialScope::Bonds => {
                        self.render_settings.bond_material = preset;
                    }
                }
                self.bump_style_rev();
                self.reset_gpu_refinement();
                self.message = format!("Material: {}", preset.label());
            }
            RenderAction::SetLight(lp) => {
                self.render_settings.light_preset = lp;
                self.reset_gpu_refinement();
                self.message = format!("Lighting: {}", lp.label());
            }
            RenderAction::SetCameraFixedLights(cam_fixed) => {
                self.render_settings.camera_fixed_lights = cam_fixed;
                self.reset_gpu_refinement();
            }
            RenderAction::ApplySuggestedLighting => {
                let (az, el, ki, exp) = self.render_settings.light_preset.suggested_sliders();
                self.render_settings.key_azimuth_deg = az;
                self.render_settings.key_elevation_deg = el;
                self.render_settings.key_intensity = ki;
                self.render_settings.exposure = exp;
                self.reset_gpu_refinement();
                self.message = format!(
                    "Applied suggested lighting for {}",
                    self.render_settings.light_preset.label()
                );
            }
            RenderAction::ResetLightingSliders => {
                let def = RenderSettings::default();
                self.render_settings.key_azimuth_deg = def.key_azimuth_deg;
                self.render_settings.key_elevation_deg = def.key_elevation_deg;
                self.render_settings.key_intensity = def.key_intensity;
                self.render_settings.exposure = def.exposure;
                self.reset_gpu_refinement();
                self.message = "Reset lighting sliders to defaults".into();
            }
            RenderAction::ToggleShadows => {
                self.render_settings.shadows = !self.render_settings.shadows;
                self.reset_gpu_refinement();
            }
            RenderAction::ToggleAo => {
                self.render_settings.ambient_occlusion = !self.render_settings.ambient_occlusion;
                self.reset_gpu_refinement();
            }
            RenderAction::ToggleOutlines => {
                self.render_settings.outlines = !self.render_settings.outlines;
                self.reset_gpu_refinement();
            }
            RenderAction::ToggleDepthCue => {
                self.render_settings.depth_cue = !self.render_settings.depth_cue;
                self.reset_gpu_refinement();
            }
            RenderAction::SetBackground(idx) => {
                if let Some(&(_, style, _)) = BG_PRESETS.get(idx as usize) {
                    self.render_settings.background = style;
                    self.reset_gpu_refinement();
                }
            }
            RenderAction::SetProjection(persp) => {
                self.view.projection = if persp {
                    Projection::Perspective { fov_y_deg: self.view.persp_fov_deg }
                } else {
                    Projection::Orthographic
                };
                self.reset_gpu_refinement();
            }
            RenderAction::ViewAxis(code) => {
                use crate::render::camera::CameraDirection;
                let dir = match code {
                    0 => CameraDirection::PosX,
                    1 => CameraDirection::NegX,
                    2 => CameraDirection::PosY,
                    3 => CameraDirection::NegY,
                    4 => CameraDirection::PosZ,
                    _ => CameraDirection::NegZ,
                };
                self.view_along_direction(dir);
            }
            RenderAction::ViewCellAxis(axis) => {
                return self.view_along_cell_axis(axis);
            }
            RenderAction::ViewAlongBond => {
                return self.view_along_picked_bond();
            }
            RenderAction::ViewNormalPlane => {
                return self.view_normal_to_picked_plane();
            }
            RenderAction::ViewBest => {
                return self.view_best_principal_axes();
            }
            RenderAction::SetSaveSlotMode(save_mode) => {
                self.render_win.save_slot_mode = save_mode;
            }
            RenderAction::CameraSlot(slot) => {
                if self.render_win.save_slot_mode {
                    self.save_camera_slot(slot);
                    self.render_win.save_slot_mode = false;
                } else {
                    return self.recall_camera_slot(slot);
                }
            }
        }
        true
    }

    pub(crate) fn apply_renderer_preference(&mut self, pref: RendererPreference) {
        self.renderer_pref = pref;
        self.reset_gpu_refinement();
        match pref {
            RendererPreference::Cpu => {
                #[cfg(feature = "gpu")]
                {
                    self.gpu_probe = None;
                }
                if self.backend.is_gpu() {
                    self.switch_to_cpu("User selected CPU".into());
                } else {
                    self.renderer_reason = "User selected CPU".into();
                }
                self.message = "Renderer: CPU (Software)".into();
            }
            RendererPreference::Gpu | RendererPreference::Auto => {
                #[cfg(feature = "gpu")]
                {
                    if pref == RendererPreference::Gpu {
                        super::settings::clear_crash_marker();
                    }
                    if !self.backend.is_gpu() {
                        self.renderer_reason = "Probing GPU...".into();
                        self.start_gpu_probe_if_needed();
                    }
                }
                #[cfg(not(feature = "gpu"))]
                {
                    self.renderer_reason = "Built without GPU feature".into();
                }
            }
        }
    }

    pub(crate) fn compute_lock_exists(&self) -> bool {
        #[cfg(test)]
        if let Some(p) = &self.test_compute_marker_path {
            return p.exists();
        }
        #[cfg(not(test))]
        if settings::has_compute_marker() {
            return true;
        }
        self.compute_crash_locked
    }

    fn persist_settings(&self) {
        #[cfg(test)]
        if let Some(p) = &self.test_settings_path {
            let _ = self.settings.save_to(p);
        }
        #[cfg(not(test))]
        self.settings.save();
    }

    fn reset_gpu_compute_action(&mut self) {
        #[cfg(test)]
        let res = settings::reset_gpu_compute_at(self.test_compute_marker_path.as_deref());
        #[cfg(not(test))]
        let res = settings::reset_gpu_compute();
        match res {
            Ok(()) => {
                self.compute_crash_locked = false;
                #[cfg(feature = "gpu")]
                {
                    self.compute_headless_disabled = false;
                }
                self.persist_settings();
                self.refresh_compute_source();
                self.message = "GPU compute crash lock cleared".into();
            }
            Err(err) => {
                self.compute_crash_locked = true;
                self.message = err;
            }
        }
    }

    pub(crate) fn save_current_settings(&mut self) {
        self.settings.renderer = self.renderer_pref;
        self.settings.compute = self.compute_pref;
        self.settings.quality = self.render_settings.quality;
        self.settings.light_preset = self.render_settings.light_preset;
        self.settings.atom_material = self.render_settings.atom_material;
        self.settings.bond_material = self.render_settings.bond_material;
        self.settings.background_rgb = self.render_settings.background.primary_rgb();
        self.persist_settings();
        self.message = "Saved render defaults to settings.ini".into();
    }

    pub(crate) fn apply_render_slider(&mut self, drag: RenderDrag, value: f32) {
        match drag {
            RenderDrag::KeyAzimuth => self.render_settings.key_azimuth_deg = value.clamp(-180.0, 180.0),
            RenderDrag::KeyElevation => self.render_settings.key_elevation_deg = value.clamp(-80.0, 80.0),
            RenderDrag::KeyIntensity => self.render_settings.key_intensity = value.clamp(0.2, 2.5),
            RenderDrag::Exposure => self.render_settings.exposure = value.clamp(0.4, 2.2),
            RenderDrag::ShadowSoftness => self.render_settings.shadow_softness = value.clamp(0.0, 1.0),
            RenderDrag::OutlineWidth => self.render_settings.outline_width = value.clamp(0.5, 4.0),
            RenderDrag::DepthCueStrength => self.render_settings.depth_cue_strength = value.clamp(0.0, 1.0),
            RenderDrag::PerspFov => {
                self.view.persp_fov_deg = value.clamp(15.0, 75.0);
                if matches!(self.view.projection, Projection::Perspective { .. }) {
                    self.view.projection = Projection::Perspective { fov_y_deg: self.view.persp_fov_deg };
                }
            }
        }
        self.reset_gpu_refinement();
    }

    pub(crate) fn draw_render_window(&mut self) {
        let Some(mut surface) = self.render_win.win.surface.take() else {
            return;
        };
        let win = self.render_win.win.window.clone();
        if let Some(size) = super::SubWindow::render_into(win.as_ref(), &mut surface, |canvas, scale| {
            self.paint_render_window(canvas, scale);
        }) {
            self.render_win.win.size = size;
        }
        self.render_win.win.surface = Some(surface);
    }

    pub(crate) fn paint_render_window(&self, canvas: &mut Canvas, scale: f32) {
        canvas.px.fill(0xf8fafc);
        let (w, h) = (canvas.w, canvas.h);
        let pad = px(12, scale);
        let layout = self.render_layout(w, h, scale);

        // Section headings and status card per tab (uses body_w so optional scrollbar never overlaps)
        let avail_w = layout.body_w;
        let heading = |canvas: &mut Canvas, x: i32, y: i32, text: &str| {
            canvas.text_ui(x, y + px(6, scale), text, 0x334155, 12.0 * scale, true, 1.0);
        };
        match self.render_win.tab {
            RenderTab::Renderer => {
                // Active renderer card
                let card_h = px(60, scale);
                canvas.rounded_rect(pad, layout.content_y, avail_w, card_h, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
                let status = self.renderer_status_line();
                canvas.text_ui(pad + px(10, scale), layout.content_y + px(18, scale), &status, 0x0f172a, 12.5 * scale, true, 1.0);
                let target_spp = self.render_settings.quality.refinement_samples();
                let detail = if self.backend.is_tier_a() && target_spp > 0 {
                    format!(
                        "Frame: {:.1} ms  |  Progressive AA: {}/{} samples",
                        self.view.full_res_frame_ms,
                        self.view.refine_samples_done.min(target_spp),
                        target_spp
                    )
                } else {
                    format!("Frame: {:.1} ms  |  Active quality: {}", self.view.full_res_frame_ms, self.render_settings.quality.label())
                };
                canvas.text_ui(pad + px(10, scale), layout.content_y + px(40, scale), &detail, 0x475569, 11.5 * scale, false, 1.0);

                heading(canvas, pad, layout.content_y + px(66, scale), "Renderer Backend");
                heading(canvas, pad, layout.content_y + px(118, scale), "Real-Time Quality Tier (Shortcut: Q)");
            }
            RenderTab::Compute => {
                let gap = px(6, scale);
                let bh = px(22, scale);
                let cs = compute_section_geometry(pad, avail_w, gap, bh, layout.content_y, scale);
                heading(canvas, pad, cs.section_heading_y, "Volumetric Compute Engine");

                let (sx, sy, sw, sh) = cs.status_card_rect;
                canvas.rounded_rect(sx, sy, sw, sh, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
                let compute_status = self.fields.compute.status_text();
                let status_col = if self.compute_lock_exists() {
                    0xb45309
                } else {
                    0x0f172a
                };
                let font_px = 11.5 * scale;
                let lines = wrap_text_ui(&compute_status, sw - px(20, scale), font_px, false);
                if lines.len() <= 1 {
                    let line = lines.first().map(String::as_str).unwrap_or("");
                    canvas.text_ui(sx + px(10, scale), sy + sh / 2, line, status_col, font_px, false, 1.0);
                } else {
                    canvas.text_ui(sx + px(10, scale), sy + px(15, scale), &lines[0], status_col, font_px, false, 1.0);
                    let second = if lines.len() == 2 {
                        lines[1].clone()
                    } else {
                        lines[1..].join(" ")
                    };
                    canvas.text_ui(sx + px(10, scale), sy + px(30, scale), &second, status_col, font_px, false, 1.0);
                }

                heading(canvas, pad, cs.device_heading_y, "Compute Device");
                heading(canvas, pad, cs.threads_heading_y, "CPU Threads");

                let (rx, ry, rw, rh) = cs.readout_rect;
                canvas.rounded_rect(rx, ry, rw, rh, 4.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
                let avail_threads = settings::available_cpu_threads();
                let resolved_threads = settings::resolve_cpu_threads(self.settings.cpu_threads, avail_threads);
                let thread_label = if self.settings.cpu_threads == 0 {
                    if resolved_threads == 1 {
                        "Auto (1 thread)".to_string()
                    } else {
                        format!("Auto ({resolved_threads} threads)")
                    }
                } else if self.settings.cpu_threads as usize > avail_threads {
                    format!("{} (capped to {})", self.settings.cpu_threads, resolved_threads)
                } else if self.settings.cpu_threads == 1 {
                    "1 thread".to_string()
                } else {
                    format!("{} threads", self.settings.cpu_threads)
                };
                let tw = Canvas::measure_text_ui(&thread_label, 11.5 * scale, true);
                canvas.text_ui(
                    rx + (rw - tw) / 2,
                    ry + rh / 2,
                    &thread_label,
                    0x1f2937,
                    11.5 * scale,
                    true,
                    1.0,
                );

                heading(canvas, pad, cs.screening_heading_y, "Screening Accuracy");
            }
            RenderTab::Materials => {
                heading(canvas, pad, layout.content_y + px(4, scale), "Apply Material To");
                heading(canvas, pad, layout.content_y + px(54, scale), "Material Presets");
                if !self.backend.is_gpu() {
                    let note_y = if layout.scrollbar.is_some() {
                        layout.content_y + px(224, scale)
                    } else {
                        layout.footer_div_y - px(12, scale)
                    };
                    canvas.text_ui(
                        pad,
                        note_y,
                        "Live PBR shading requires GPU; selected presets also apply to publication exports.",
                        0x64748b,
                        11.0 * scale,
                        false,
                        1.0,
                    );
                }
            }
            RenderTab::Lighting => {
                heading(canvas, pad, layout.content_y + px(4, scale), "Lighting Presets");
                heading(canvas, pad, layout.content_y + px(78, scale), "Light Reference Frame");
            }
            RenderTab::Effects => {
                heading(canvas, pad, layout.content_y + px(4, scale), "Real-Time Visual Effects");
                let bg_y = layout.content_y + px(216, scale);
                heading(canvas, pad, bg_y, "Background Style");
            }
            RenderTab::Camera => {
                heading(canvas, pad, layout.content_y + px(4, scale), "Projection (Shortcut: C)");
                heading(canvas, pad, layout.content_y + px(92, scale), "Standard Directions (X / Y / Z, Shift = opposite)");
                heading(canvas, pad, layout.content_y + px(142, scale), "Crystal & Molecular Alignment");
                heading(canvas, pad, layout.content_y + px(220, scale), "Saved Camera Views (1-9)");
            }
        }

        // Paint scrollable body sliders and buttons first using unclipped paint rectangles
        for (sl, &paint_track) in layout.sliders.iter().zip(&layout.slider_paint_tracks) {
            paint_slider(canvas, sl, paint_track, scale);
        }
        for i in layout.header_count..layout.footer_start {
            let c = &layout.controls[i];
            let hovered = c.enabled
                && (self.render_win.win.btn_hover == Some(i)
                    || self.render_win.win.btn_focus == Some(i));
            draw_button_state(
                canvas,
                layout.paint_rects[i],
                c.label,
                c.active,
                hovered,
                c.enabled,
                scale,
            );
        }

        // Mask fixed header and fixed footer regions so scrolled body content clips cleanly
        let header_mask_end = layout.view_top.clamp(0, h);
        if w > 0 && header_mask_end > 0 {
            canvas.px[..(header_mask_end * w) as usize].fill(0xf8fafc);
        }
        let footer_mask_start = layout.footer_div_y.clamp(0, h);
        if w > 0 && footer_mask_start < h {
            canvas.px[(footer_mask_start * w) as usize..].fill(0xf8fafc);
        }

        let sep_y = layout.view_top - 1;
        for x in pad..(w - pad) {
            canvas.set(x, sep_y, 0xe2e8f0);
            canvas.set(x, layout.footer_div_y, 0xe2e8f0);
        }

        // Paint fixed header tabs and fixed footer buttons on top of the masks
        for i in (0..layout.header_count).chain(layout.footer_start..layout.controls.len()) {
            let c = &layout.controls[i];
            let hovered = c.enabled
                && (self.render_win.win.btn_hover == Some(i)
                    || self.render_win.win.btn_focus == Some(i));
            draw_button_state(
                canvas,
                layout.paint_rects[i],
                c.label,
                c.active,
                hovered,
                c.enabled,
                scale,
            );
        }

        if let Some(sb) = layout.scrollbar {
            VerticalScrollbar::paint(
                canvas,
                sb,
                self.render_win.win.mouse,
                self.render_win.scrollbar.dragging,
                scale,
            );
        }

        let btns = Self::render_toolbar_buttons(&layout);
        self.render_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
    }

    pub(crate) fn render_mouse_wheel(&mut self, steps: f32) -> bool {
        let (w, h) = self.render_win.win.size;
        let scale = self.render_win.win.scale();
        let layout = self.render_layout(w, h, scale);
        let Some(sb) = layout.scrollbar else {
            return false;
        };
        let step_px = (px(32, scale) as f32 * (-steps)).round() as isize;
        if step_px == 0 {
            return false;
        }
        let cur = self.render_win.scroll_y.min(sb.max_scroll);
        let next = (cur as isize + step_px).clamp(0, sb.max_scroll as isize) as usize;
        if next != self.render_win.scroll_y {
            self.render_win.scroll_y = next;
            let refreshed = self.render_layout(w, h, scale);
            let btns = Self::render_toolbar_buttons(&refreshed);
            let _ = self
                .render_win
                .win
                .update_toolbar_hover_at(&btns, std::time::Instant::now());
            true
        } else {
            false
        }
    }

    pub(crate) fn render_mouse_move(&mut self) -> bool {
        let (w, h) = self.render_win.win.size;
        let scale = self.render_win.win.scale();
        let layout = self.render_layout(w, h, scale);
        if self.render_win.scrollbar.dragging
            && let Some(sb) = layout.scrollbar
        {
            VerticalScrollbar::mouse_move(
                sb,
                self.render_win.win.mouse.1,
                &self.render_win.scrollbar,
                &mut self.render_win.scroll_y,
            );
            return true;
        }
        if let Some(drag) = self.render_win.drag
            && let Some(sl) = layout.sliders.iter().find(|s| s.drag == drag && s.enabled)
        {
            let frac = ((self.render_win.win.mouse.0 - sl.track.0 as f32)
                / sl.track.2.max(1) as f32)
                .clamp(0.0, 1.0);
            let val = sl.min + frac * (sl.max - sl.min);
            self.apply_render_slider(drag, val);
            return true;
        }
        let btns = Self::render_toolbar_buttons(&layout);
        self.render_win
            .win
            .update_toolbar_hover_at(&btns, std::time::Instant::now())
    }

    pub(crate) fn render_mouse_down(&mut self) -> bool {
        let (w, h) = self.render_win.win.size;
        let scale = self.render_win.win.scale();
        let pt = self.render_win.win.mouse;
        let layout = self.render_layout(w, h, scale);
        self.render_win.win.btn_focus = None;

        if let Some(sb) = layout.scrollbar
            && VerticalScrollbar::mouse_down(
                sb,
                pt,
                &mut self.render_win.scrollbar,
                &mut self.render_win.scroll_y,
            )
        {
            return true;
        }

        for sl in &layout.sliders {
            if sl.enabled && rect::contains(sl.track, pt) {
                self.render_win.drag = Some(sl.drag);
                let frac = ((pt.0 - sl.track.0 as f32) / sl.track.2.max(1) as f32).clamp(0.0, 1.0);
                let val = sl.min + frac * (sl.max - sl.min);
                self.apply_render_slider(sl.drag, val);
                return true;
            }
        }

        for c in &layout.controls {
            if c.enabled && rect::contains(c.rect, pt) {
                return self.trigger_render_action(c.action);
            }
        }
        false
    }

    pub(crate) fn render_mouse_up(&mut self) -> bool {
        let sb_end = VerticalScrollbar::mouse_up(&mut self.render_win.scrollbar);
        self.render_win.drag.take().is_some() || sb_end
    }
}

fn paint_slider(canvas: &mut Canvas, sl: &RenderSlider, track: Rect, scale: f32) {
    let label_col = if sl.enabled { 0x334155 } else { 0x94a3b8 };
    let val_col = if sl.enabled { 0x1e40af } else { 0x94a3b8 };
    let ty = track.1 - px(9, scale);
    canvas.text_ui(track.0, ty, sl.label, label_col, 11.5 * scale, false, 1.0);
    let vw = Canvas::measure_text_ui(&sl.value_text, 11.5 * scale, true);
    canvas.text_ui(track.0 + track.2 - vw, ty, &sl.value_text, val_col, 11.5 * scale, true, 1.0);

    let bar_h = px(6, scale).max(4);
    let bar_y = track.1 + (track.3 - bar_h) / 2;
    let track_bg = if sl.enabled { 0xe2e8f0 } else { 0xf1f5f9 };
    let track_bd = if sl.enabled { 0xcbd5e1 } else { 0xe2e8f0 };
    canvas.rounded_rect(track.0, bar_y, track.2, bar_h, (bar_h as f32) * 0.5, track_bg, track_bd, 1.0);

    let frac = ((sl.value - sl.min) / (sl.max - sl.min).max(1e-5)).clamp(0.0, 1.0);
    let fill_w = ((track.2 as f32) * frac).round() as i32;
    if fill_w > 2 {
        let fill_col = if sl.enabled { 0x2563eb } else { 0xcbd5e1 };
        canvas.rounded_rect(track.0, bar_y, fill_w, bar_h, (bar_h as f32) * 0.5, fill_col, fill_col, 1.0);
    }

    let knob_x = track.0 as f32 + (track.2 as f32) * frac;
    let knob_y = (track.1 + track.3 / 2) as f32;
    let knob_r = 6.0 * scale;
    let knob_fill = if sl.enabled { 0xffffff } else { 0xf8fafc };
    let knob_bd = if sl.enabled { 0x2563eb } else { 0xcbd5e1 };
    canvas.circle_2d(knob_x, knob_y, knob_r, knob_fill, knob_bd);
}

fn material_desc(m: MaterialPreset) -> &'static str {
    match m {
        MaterialPreset::Plastic => "Classic glossy dielectric plastic with crisp specular highlights.",
        MaterialPreset::Matte => "Soft diffuse matte finish with minimal specular reflection.",
        MaterialPreset::Rubber => "High-roughness elastomer surface with subtle sheen.",
        MaterialPreset::GlossyCandy => "Ultra-glossy clearcoat with warm wrapped subsurface diffuse.",
        MaterialPreset::Ceramic => "Glazed porcelain finish with dual specular clearcoat.",
        MaterialPreset::Metal => "Metallic PBR surface tinted by element color.",
        MaterialPreset::BrushedMetal => "Anisotropic brushed metallic grain in 3D object space.",
        MaterialPreset::Chrome => "Mirror-like polished chrome with crisp studio reflections.",
        MaterialPreset::Gold => "Warm polished gold metallic surface.",
        MaterialPreset::Copper => "Satin rose-copper metallic surface.",
        MaterialPreset::Silver => "Bright specular sterling silver finish.",
        MaterialPreset::Glass => "Reflective refractive glass look with Fresnel edge glow.",
        MaterialPreset::FrostedGlass => "Satin-etched translucent frosted glass.",
        MaterialPreset::Wood => "Procedural 3D wood grain rings with warm satin clearcoat.",
        MaterialPreset::Marble => "Procedural 3D veined stone marble with glossy polish.",
        MaterialPreset::Velvet => "Soft micro-fiber velvet with bright grazing rim sheen.",
        MaterialPreset::Pearl => "Iridescent mother-of-pearl finish with angle-shifted tint.",
        MaterialPreset::Toon => "Stylized quantized cel-shaded bands for clean diagrams.",
        MaterialPreset::Flat => "Unlit flat element color for schematic illustrations.",
    }
}

fn light_desc(l: LightPreset) -> &'static str {
    match l {
        LightPreset::Headlight => "Fast classic headlight shading matching CPU renderer.",
        LightPreset::StudioThreePoint => "Balanced warm key, cool fill, and crisp rim backlight.",
        LightPreset::SoftBox => "Broad soft overhead studio panels with gentle falloff.",
        LightPreset::Sunlight => "High-contrast warm directional sun with cool sky bounce.",
        LightPreset::Overcast => "Diffused shadow-softening overcast sky dome.",
        LightPreset::RimBacklit => "Dramatic silhouette rim highlights from behind.",
        LightPreset::Flat => "Even high-ambient illumination minimizing harsh shadows.",
    }
}
