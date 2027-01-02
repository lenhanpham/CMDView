//! Trạng thái ứng dụng `App` (đã gom thành các nhóm cấu trúc con gọn gàng) và các module chức năng.

mod camera_views;
mod color_picker;
pub(crate) mod compute_slot;
pub(crate) mod dialogs;
pub(crate) mod events;
mod export_actions;
pub(crate) mod fields;
pub(crate) mod hybrid_esp;
mod input;
mod loading;
mod menu;
mod molecule;
mod properties_view;
mod render_backend;
mod render_view;
mod scene;
pub(crate) mod settings;
mod spectra_view;
pub(crate) mod surface_build;
mod surface_view;
mod trajectory_view;
mod uvvis_view;
mod vibration_view;
mod windows;
#[cfg(test)]
mod tests;

pub(crate) use dialogs::{PendingTraj, SaveWarnPrompt, TrajPrompt};
pub(crate) use events::{UserEvent, Waker};
pub(crate) use windows::SubWindow;

use crate::chem::bonds::{Bond, Method};
use crate::chem::{len, sub, Atom, PairGrid};
use crate::io::formats;
use crate::io::trajectory::{EnergyUnit, Trajectory};
use crate::io::uvvis::{
    Broadening, OpticalAxis, OpticalKind, Polarization, SpinFilter, UvVisSpectrum, VaspOpticalMode,
};
use crate::io::vibrations::{SpectrumKind, Vibrations};
use crate::render::camera::Projection;
use crate::render::material::RenderSettings;
use crate::render::scene::{AtomInstance, BondInstance, SceneRevisions};
use crate::ui::TextInput;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;
use winit::event::MouseButton;
use winit::keyboard::ModifiersState;
use winit::window::Window;

pub(crate) const MIN_ZOOM: f32 = 0.000001;
pub(crate) const MAX_ZOOM: f32 = 10_000.0;
pub(crate) const STRIDES: [usize; 7] = [1, 2, 5, 10, 50, 100, 500];

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Style {
    BallAndStick,
    Sphere,
    Stick,
}

#[derive(Clone, Copy)]
struct AtomElemCache {
    color: u32,
    cov: f32,
    vdw: f32,
    is_h: bool,
    text_color: u32,
}

struct Molecule {
    atoms: Vec<Atom>,
    elem_cache: Vec<AtomElemCache>,
    elem_cache_dirty: bool,
    label_cache: Vec<String>,
    label_cache_mode: (bool, bool),
    bonds: Vec<Bond>,
    pairs: Vec<(usize, usize)>,
    pair_grid: PairGrid,
    file_bonds: formats::FileBonds,
    method: Method,
    cell: Option<[f64; 6]>,
    origin: [f32; 3],
    source_path: Option<PathBuf>,
    analysis_path: Option<PathBuf>,
    source_fingerprint: Option<crate::io::export::FileFingerprint>,
    source_record_count: usize,
    save_policy: crate::io::export::SaveTargetPolicy,
    gaussian_template: Option<String>,
}

struct ViewState {
    rot: [[f32; 3]; 3],
    zoom: f32,
    pan: (f32, f32),
    size: f32,
    style: Style,
    show_h: bool,
    symbols: bool, // tên nguyên tố (phím L)
    numbers: bool, // số thứ tự (phím N)
    axes: bool,    // trục tọa độ (phím A)
    kekule: bool,
    show_cell: bool,
    show_menu: bool,
    menu_hover: Option<usize>,
    menu_focus: Option<usize>,
    tooltip: crate::ui::TooltipState,
    open_submenu: Option<menu::OpenSubmenu>,
    sub_hover: Option<usize>,
    sub_focus: Option<usize>,
    sub_tooltip: crate::ui::TooltipState,
    open_flyout: Option<menu::OpenFlyout>,
    fly_hover: Option<usize>,
    fly_focus: Option<usize>,
    fly_tooltip: crate::ui::TooltipState,
    analyse_avail: Option<(bool, bool, bool, bool)>,
    show_info: bool,
    projection: Projection,
    persp_fov_deg: f32,
    saved_views: [Option<camera_views::SavedCameraView>; 9],
    cam_transition: Option<camera_views::CameraTransition>,
    refine_samples_done: u32,
    refine_step_pending: bool,
    refine_due: Option<Instant>,
    gpu_slow_frames: u32,
    gpu_interactive_1x: bool,
    projected: Vec<(f32, f32, f32, f32)>, // x, y, độ sâu, bán kính (computed on demand for picking/tests)
    last_k: f32,
    last_size: (i32, i32),
    last_draw_start: Option<Instant>,
    pending_main_redraw: bool,
    full_res_frame_ms: f32,
    interactive_div: i32,
    full_res_due: Option<Instant>,
    overlay_dirty: bool,
    active_renderer_status: Option<String>,
    last_scale_factor: Option<f64>,
}

/// Cached world-space instance buffers and revision counters feeding `SceneFrame`.
struct SceneCache {
    revs: SceneRevisions,
    atoms_geom_rev: u64,
    atoms_show_h: bool,
    atoms_for_export: bool,
    atoms_pick_sig: u64,
    atoms_mat_idx: u16,
    atoms_auto_metal: bool,
    atom_instances: Vec<AtomInstance>,

    bonds_topo_rev: u64,
    bonds_kekule: bool,
    bonds_clip_pbc: bool,
    bond_instances: Vec<BondInstance>,

    /// Reusable color buffers aligned 1:1 with currently visible surface meshes.
    /// Key = `Some((surf_id, mesh_idx, n_verts, cm_id, min_bits, max_bits, rev))` for mapped meshes, `None` for uniform.
    surface_color_keys: Vec<Option<(usize, usize, usize, u8, u32, u32, bool)>>,
    surface_colors: Vec<Vec<u32>>,
}

impl Default for SceneCache {
    fn default() -> Self {
        Self {
            revs: SceneRevisions {
                geometry: 1,
                topology: 1,
                style: 1,
                labels: 1,
                surfaces: 1,
            },
            atoms_geom_rev: 0,
            atoms_show_h: true,
            atoms_for_export: false,
            atoms_pick_sig: 0,
            atoms_mat_idx: u16::MAX,
            atoms_auto_metal: false,
            atom_instances: Vec::new(),
            bonds_topo_rev: 0,
            bonds_kekule: false,
            bonds_clip_pbc: false,
            bond_instances: Vec::new(),
            surface_color_keys: Vec::new(),
            surface_colors: Vec::new(),
        }
    }
}

struct TrajState {
    trajectory: Option<Trajectory>,
    trajectory_path: Option<PathBuf>,
    frame_buf: Vec<[f32; 3]>,
    step_label: Option<String>,
    current_step: usize,
    stride: usize,
    stride_input: Option<TextInput>,
    energy_unit: EnergyUnit,
    playing: bool,
    next_frame: Option<Instant>,
}

struct PlotWin {
    win: SubWindow,
    hover: Option<usize>,
    dragging: bool,
    want: bool,
}

struct VibWin {
    win: SubWindow,
    hover: Option<usize>,
    scroll: usize,
    scrollbar: crate::ui::ScrollbarState,
    want: bool,
}

struct SpectraWin {
    win: SubWindow,
    kind: SpectrumKind,
    transmittance: bool,
    show_sticks: bool,
    show_grid: bool,
    want: bool,
}

struct UvVisWin {
    win: SubWindow,
    spectrum: Option<UvVisSpectrum>,
    kind: OpticalKind,
    axis: OpticalAxis,
    broadening: Broadening,
    fwhm_ev: f32,
    fwhm_input: Option<TextInput>,
    spin: SpinFilter,
    vasp_mode: VaspOpticalMode,
    pol: Polarization,
    show_sticks: bool,
    show_grid: bool,
    selected: Option<usize>,
    hover_row: Option<usize>,
    scroll: usize,
    scrollbar: crate::ui::ScrollbarState,
    want: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub(crate) enum PropsTab {
    #[default]
    Summary,
    Charges,
    Forces,
}

struct PropsWin {
    win: SubWindow,
    want: bool,
    data: Option<crate::io::properties::MolecularProperties>,
    attached_wf_path: Option<PathBuf>,
    wf_format_id: Option<String>,
    tab: PropsTab,
    charge_scheme: usize,
    scroll: usize,
    hover_row: Option<usize>,
    selected_atom: Option<usize>,
    scrollbar: crate::ui::ScrollbarState,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SurfaceTab {
    Orbitals,
    Densities,
    Fields,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SurfaceDrag {
    Iso,
    Opacity,
    Gloss,
    OutlineWidth,
    ListScroll,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum SurfaceTextField {
    Iso,
    MapMin,
    MapMax,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ColorTarget {
    SurfacePos,
    SurfaceNeg,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum ColorDrag {
    Wheel,
    Value,
}

struct ColorPickerWin {
    win: SubWindow,
    target: Option<ColorTarget>,
    surface_id: Option<usize>,
    original_rgb: u32,
    hue: f32,
    sat: f32,
    val: f32,
    drag: Option<ColorDrag>,
}

struct SurfaceWin {
    win: SubWindow,
    want: bool,
    tab: SurfaceTab,
    spin_filter: Option<crate::chem::basis::Spin>,
    selected_mo: Option<usize>,
    mo_scroll: usize,
    hover_mo: Option<usize>,
    dens_scroll: usize,
    hover_dens: Option<usize>,
    field_scroll: usize,
    hover_field: Option<usize>,
    drag: Option<SurfaceDrag>,
    scrollbar: crate::ui::ScrollbarState,
    active_input: Option<(SurfaceTextField, TextInput)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RenderTab {
    Renderer,
    Materials,
    Lighting,
    Effects,
    Camera,
    Compute,
}

impl RenderTab {
    #[cfg(test)]
    pub(crate) const ALL: [RenderTab; 6] = [
        RenderTab::Renderer,
        RenderTab::Materials,
        RenderTab::Lighting,
        RenderTab::Effects,
        RenderTab::Camera,
        RenderTab::Compute,
    ];

    pub(crate) const fn is_visual(self) -> bool {
        !matches!(self, RenderTab::Compute)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum MaterialScope {
    All,
    Atoms,
    Bonds,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum RenderDrag {
    KeyAzimuth,
    KeyElevation,
    KeyIntensity,
    Exposure,
    ShadowSoftness,
    OutlineWidth,
    DepthCueStrength,
    PerspFov,
}

struct RenderWin {
    win: SubWindow,
    want: bool,
    tab: RenderTab,
    last_visual_tab: RenderTab,
    mat_scope: MaterialScope,
    save_slot_mode: bool,
    drag: Option<RenderDrag>,
    scroll_y: usize,
    scrollbar: crate::ui::ScrollbarState,
}

struct ExportWin {
    win: SubWindow,
    cached_bounds: Option<(f32, f32, i32, i32, f32)>,
}

struct VibState {
    vibrations: Option<Vibrations>,
    mode: Option<usize>,
    playing: bool,
    amp: f32,
    amp_input: Option<TextInput>,
    phase: f32,
    last_tick: Option<Instant>,
    vectors: bool,
    scale_factor: f32,
    scale_input: Option<TextInput>,
}

pub(crate) enum PubExportJob {
    CpuPathTrace {
        path: PathBuf,
        w: u32,
        h: u32,
        dpi: u32,
        transparent: bool,
        bit16: bool,
        tiles_done: Arc<std::sync::atomic::AtomicUsize>,
        total_tiles: usize,
        cancel: Arc<std::sync::atomic::AtomicBool>,
        rx: std::sync::mpsc::Receiver<Option<Vec<[f32; 4]>>>,
    },
    #[cfg(feature = "gpu")]
    GpuPathTrace {
        path: PathBuf,
        w: u32,
        h: u32,
        dpi: u32,
        transparent: bool,
        bit16: bool,
        job: Box<crate::render::gpu::pathtrace::GpuPathTraceJob>,
    },
}

pub(crate) struct ErrorPrompt {
    pub(crate) title: String,
    pub(crate) raw_msg: String,
    pub(crate) lines: Vec<String>,
    pub(crate) wrapped_key: (i32, i32),
    pub(crate) is_error: bool,
    pub(crate) presented: bool,
    pub(crate) shield_until: Option<Instant>,
    pub(crate) retry_redraw_due: Option<Instant>,
}

struct Dialogs {
    export_dpi: u32,
    export_mode: crate::render::raytrace::PubRenderMode,
    export_size_preset: crate::render::raytrace::PubSizePreset,
    export_samples: u32,
    export_transparent: bool,
    export_bit16: bool,
    export_prompt: Option<TextInput>,
    pub_job: Option<PubExportJob>,
    traj_prompt: Option<TrajPrompt>,
    error_prompt: Option<ErrorPrompt>,
    save_warn_prompt: Option<SaveWarnPrompt>,
    native_dialog_closed_at: Option<Instant>,
    #[cfg(test)]
    pub(crate) test_next_save_path: Option<PathBuf>,
    #[cfg(test)]
    pub(crate) test_simulate_native_dialog_close: bool,
}

struct InputState {
    mouse: (f32, f32),
    pressed_button: Option<MouseButton>,
    drag: Option<MouseButton>,
    moved: f32,
    mods: ModifiersState,
    last_bond_click: Option<(usize, Instant)>,
    pick: Vec<usize>,
}

pub(crate) struct App {
    window: Option<Arc<Window>>,
    backend: render_backend::RenderBackend,
    render_settings: RenderSettings,
    #[allow(dead_code)]
    settings: settings::Settings,
    #[allow(dead_code)]
    renderer_pref: settings::RendererPreference,
    #[allow(dead_code)]
    compute_pref: settings::ComputePreference,
    compute_crash_locked: bool,
    renderer_reason: String,
    #[cfg(feature = "gpu")]
    gpu_probe: Option<crate::gpu::probe::PendingGpuProbe>,
    #[cfg(feature = "gpu")]
    gpu_loss_tracker: crate::gpu::context::LossTracker,
    #[cfg(feature = "gpu")]
    gpu_last_adapter: Option<(crate::gpu::probe::AdapterSummary, crate::gpu::probe::GpuTier)>,
    #[cfg(feature = "gpu")]
    compute_headless_loss: crate::gpu::context::LossTracker,
    #[cfg(feature = "gpu")]
    compute_headless_disabled: bool,
    #[cfg(feature = "gpu")]
    compute_headless_inflight: Option<u64>,
    #[cfg(feature = "gpu")]
    compute_init_rx: Option<(u64, std::sync::mpsc::Receiver<u64>)>,
    scene_cache: SceneCache,
    message: String,
    mol: Molecule,
    view: ViewState,
    traj: TrajState,
    plot: PlotWin,
    vib_win: VibWin,
    spectra: SpectraWin,
    uvvis: UvVisWin,
    props_win: PropsWin,
    surf_win: SurfaceWin,
    render_win: RenderWin,
    export_win: ExportWin,
    color_win: ColorPickerWin,
    pub(crate) fields: fields::FieldState,
    #[cfg(test)]
    pub(crate) test_force_gpu_preview: bool,
    #[cfg(test)]
    pub(crate) test_compute_marker_path: Option<PathBuf>,
    #[cfg(test)]
    pub(crate) test_settings_path: Option<PathBuf>,
    vib: VibState,
    dialogs: Dialogs,
    input: InputState,
}

impl App {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::new_internal(
            settings::Settings::default(),
            settings::RendererPreference::Cpu,
            settings::ComputePreference::Cpu,
            false,
        )
    }

    pub(crate) fn new_with_cli(
        cli_renderer: Option<settings::RendererPreference>,
        cli_compute: Option<settings::ComputePreference>,
    ) -> Self {
        let saved = settings::Settings::load();
        let env_val = settings::env_renderer_override();
        let pref = settings::resolve_renderer_preference(cli_renderer, env_val.as_deref(), saved.renderer);
        let compute_env = settings::env_compute_override();
        let compute_pref =
            settings::resolve_compute_preference(cli_compute, compute_env, saved.compute);
        let compute_crash_locked = settings::has_compute_marker();
        Self::new_internal(saved, pref, compute_pref, compute_crash_locked)
    }

    fn new_internal(
        saved: settings::Settings,
        renderer_pref: settings::RendererPreference,
        compute_pref: settings::ComputePreference,
        compute_crash_locked: bool,
    ) -> Self {
        let render_settings = saved.to_render_settings();
        #[cfg(not(feature = "gpu"))]
        let initial_reason = "Built without GPU feature".to_string();
        #[cfg(feature = "gpu")]
        let initial_reason = if renderer_pref == settings::RendererPreference::Cpu {
            "User selected CPU".to_string()
        } else {
            "Probing GPU...".to_string()
        };
        let mut fields = fields::FieldState::default();
        fields.compute_pref = compute_pref;
        fields.sync_compute_settings(saved.cpu_threads, saved.screening);
        let mut a = App {
            window: None,
            backend: render_backend::RenderBackend::default(),
            render_settings,
            settings: saved,
            renderer_pref,
            compute_pref,
            compute_crash_locked,
            renderer_reason: initial_reason,
            #[cfg(feature = "gpu")]
            gpu_probe: None,
            #[cfg(feature = "gpu")]
            gpu_loss_tracker: crate::gpu::context::LossTracker::default(),
            #[cfg(feature = "gpu")]
            gpu_last_adapter: None,
            #[cfg(feature = "gpu")]
            compute_headless_loss: crate::gpu::context::LossTracker::default(),
            #[cfg(feature = "gpu")]
            compute_headless_disabled: false,
            #[cfg(feature = "gpu")]
            compute_headless_inflight: None,
            #[cfg(feature = "gpu")]
            compute_init_rx: None,
            scene_cache: SceneCache::default(),
            message: format!(
                "Drag and drop a coordinate file ({}) into the window",
                formats::supported_formats_label()
            ),
            mol: Molecule {
                atoms: vec![],
                elem_cache: vec![],
                elem_cache_dirty: true,
                label_cache: vec![],
                label_cache_mode: (false, false),
                bonds: vec![],
                pairs: vec![],
                pair_grid: PairGrid::default(),
                file_bonds: vec![],
                method: Method::Valence,
                cell: None,
                origin: [0.0; 3],
                source_path: None,
                analysis_path: None,
                source_fingerprint: None,
                source_record_count: 0,
                save_policy: crate::io::export::SaveTargetPolicy::DirectSaveAs,
                gaussian_template: None,
            },
            view: ViewState {
                rot: [[0.0; 3]; 3],
                zoom: 1.0,
                pan: (0.0, 0.0),
                size: 1.0,
                style: Style::BallAndStick,
                show_h: true,
                symbols: false,
                numbers: false,
                axes: true,
                kekule: false,
                show_cell: true,
                show_menu: true,
                menu_hover: None,
                menu_focus: None,
                tooltip: crate::ui::TooltipState::default(),
                open_submenu: None,
                sub_hover: None,
                sub_focus: None,
                sub_tooltip: crate::ui::TooltipState::default(),
                open_flyout: None,
                fly_hover: None,
                fly_focus: None,
                fly_tooltip: crate::ui::TooltipState::default(),
                analyse_avail: None,
                show_info: false,
                projection: Projection::Orthographic,
                persp_fov_deg: 35.0,
                saved_views: [None; 9],
                cam_transition: None,
                refine_samples_done: 0,
                refine_step_pending: false,
                refine_due: None,
                gpu_slow_frames: 0,
                gpu_interactive_1x: false,
                projected: vec![],
                last_k: 1.0,
                last_size: (900, 700),
                last_draw_start: None,
                pending_main_redraw: false,
                full_res_frame_ms: 0.0,
                interactive_div: 1,
                full_res_due: None,
                overlay_dirty: true,
                active_renderer_status: None,
                last_scale_factor: None,
            },
            traj: TrajState {
                trajectory: None,
                trajectory_path: None,
                frame_buf: vec![],
                step_label: None,
                current_step: 0,
                stride: 1,
                stride_input: None,
                energy_unit: EnergyUnit::KcalMol,
                playing: false,
                next_frame: None,
            },
            plot: PlotWin {
                win: SubWindow::new((680, 420)),
                hover: None,
                dragging: false,
                want: false,
            },
            vib_win: VibWin {
                win: SubWindow::new((540, 520)),
                hover: None,
                scroll: 0,
                scrollbar: crate::ui::ScrollbarState::default(),
                want: false,
            },
            spectra: SpectraWin {
                win: SubWindow::new((700, 420)),
                kind: SpectrumKind::Ir,
                transmittance: false,
                show_sticks: true,
                show_grid: true,
                want: false,
            },
            uvvis: UvVisWin {
                win: SubWindow::new((780, 560)),
                spectrum: None,
                kind: OpticalKind::UvVis,
                axis: OpticalAxis::Nm,
                broadening: Broadening::Gaussian,
                fwhm_ev: 0.30,
                fwhm_input: None,
                spin: SpinFilter::All,
                vasp_mode: VaspOpticalMode::Absorption,
                pol: Polarization::Iso,
                show_sticks: true,
                show_grid: true,
                selected: None,
                hover_row: None,
                scroll: 0,
                scrollbar: crate::ui::ScrollbarState::default(),
                want: false,
            },
            props_win: PropsWin {
                win: SubWindow::new((660, 520)),
                want: false,
                data: None,
                attached_wf_path: None,
                wf_format_id: None,
                tab: PropsTab::Summary,
                charge_scheme: 0,
                scroll: 0,
                hover_row: None,
                selected_atom: None,
                scrollbar: crate::ui::ScrollbarState::default(),
            },
            surf_win: SurfaceWin {
                win: SubWindow::new((840, 620)),
                want: false,
                tab: SurfaceTab::Fields,
                spin_filter: None,
                selected_mo: None,
                mo_scroll: 0,
                hover_mo: None,
                dens_scroll: 0,
                hover_dens: None,
                field_scroll: 0,
                hover_field: None,
                drag: None,
                scrollbar: crate::ui::ScrollbarState::default(),
                active_input: None,
            },
            render_win: RenderWin {
                win: SubWindow::new((520, 560)),
                want: false,
                tab: RenderTab::Renderer,
                last_visual_tab: RenderTab::Renderer,
                mat_scope: MaterialScope::All,
                save_slot_mode: false,
                drag: None,
                scroll_y: 0,
                scrollbar: crate::ui::ScrollbarState::default(),
            },
            export_win: ExportWin {
                win: SubWindow::new((460, 276)),
                cached_bounds: None,
            },
            color_win: ColorPickerWin {
                win: SubWindow::new((280, 326)),
                target: None,
                surface_id: None,
                original_rgb: 0x2563eb,
                hue: 221.0,
                sat: 0.84,
                val: 0.92,
                drag: None,
            },
            fields,
            #[cfg(test)]
            test_force_gpu_preview: false,
            #[cfg(test)]
            test_compute_marker_path: None,
            #[cfg(test)]
            test_settings_path: None,
            vib: VibState {
                vibrations: None,
                mode: None,
                playing: false,
                amp: 0.45,
                amp_input: None,
                phase: 0.0,
                last_tick: None,
                vectors: false,
                scale_factor: 1.0,
                scale_input: None,
            },
            dialogs: Dialogs {
                export_dpi: 300,
                export_mode: crate::render::raytrace::PubRenderMode::FastRaster,
                export_size_preset: crate::render::raytrace::PubSizePreset::AutoDpi,
                export_samples: 64,
                export_transparent: false,
                export_bit16: false,
                export_prompt: None,
                pub_job: None,
                traj_prompt: None,
                error_prompt: None,
                save_warn_prompt: None,
                native_dialog_closed_at: None,
                #[cfg(test)]
                test_next_save_path: None,
                #[cfg(test)]
                test_simulate_native_dialog_close: false,
            },
            input: InputState {
                mouse: (0.0, 0.0),
                pressed_button: None,
                drag: None,
                moved: 0.0,
                mods: ModifiersState::empty(),
                last_bond_click: None,
                pick: vec![],
            },
        };
        a.refresh_compute_source();
        a.reset();
        a
    }

    pub(crate) fn uses_gpu_iso_preview(&self) -> bool {
        #[cfg(test)]
        {
            self.backend.is_gpu() || self.test_force_gpu_preview
        }
        #[cfg(not(test))]
        {
            self.backend.is_gpu()
        }
    }

    pub(crate) fn reset(&mut self) {
        self.view.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        self.view.zoom = 1.0;
        self.view.pan = (0.0, 0.0);
        self.view.cam_transition = None;
        self.view.gpu_interactive_1x = false;
        self.reset_gpu_refinement();
        self.input.pick.clear();
        self.bump_geometry_rev();
        if !self.mol.atoms.is_empty() {
            let has_visible = (0..self.mol.atoms.len()).any(|i| self.visible(i));
            let delta = if has_visible {
                bounding_center(
                    (0..self.mol.atoms.len())
                        .filter(|&i| self.visible(i))
                        .map(|i| self.mol.atoms[i].p),
                )
            } else {
                bounding_center(self.mol.atoms.iter().map(|a| a.p))
            };
            for a in &mut self.mol.atoms {
                a.p = sub(a.p, delta);
            }
            self.mol.origin = [
                self.mol.origin[0] + delta[0],
                self.mol.origin[1] + delta[1],
                self.mol.origin[2] + delta[2],
            ];
            let max_r = (0..self.mol.atoms.len())
                .filter(|&i| !has_visible || self.visible(i))
                .map(|i| len(self.mol.atoms[i].p))
                .fold(1.0, f32::max);
            self.view.size = max_r + 1.0;
        } else if let Some(cell_vecs) = self.mol.cell.and_then(formats::cell_vectors) {
            let world_center = cell_center(cell_vecs);
            self.mol.origin = world_center;
            let max_r = cell_corners(cell_vecs, world_center)
                .into_iter()
                .map(len)
                .fold(1.0, f32::max);
            self.view.size = max_r + 1.0;
        }
    }
}

/// Tâm hình học của ô mạng đơn vị trong tọa độ thực: `0.5 * (va + vb + vc)`.
pub(crate) fn cell_center([va, vb, vc]: [[f32; 3]; 3]) -> [f32; 3] {
    [
        0.5 * (va[0] + vb[0] + vc[0]),
        0.5 * (va[1] + vb[1] + vc[1]),
        0.5 * (va[2] + vb[2] + vc[2]),
    ]
}

/// Tọa độ 8 đỉnh ô mạng đơn vị sau khi dịch tâm về `origin`.
pub(crate) fn cell_corners([va, vb, vc]: [[f32; 3]; 3], origin: [f32; 3]) -> [[f32; 3]; 8] {
    let mut corners = [[0.0; 3]; 8];
    for (idx, c) in corners.iter_mut().enumerate() {
        let fa = (idx & 1) as f32;
        let fb = ((idx >> 1) & 1) as f32;
        let fc = ((idx >> 2) & 1) as f32;
        *c = [
            fa * va[0] + fb * vb[0] + fc * vc[0] - origin[0],
            fa * va[1] + fb * vb[1] + fc * vc[1] - origin[1],
            fa * va[2] + fb * vb[2] + fc * vc[2] - origin[2],
        ];
    }
    corners
}

/// Tính trung điểm hộp bao (bounding box center) của tập hợp điểm 3D.
pub(crate) fn bounding_center(pts: impl Iterator<Item = [f32; 3]>) -> [f32; 3] {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    let mut any = false;
    for p in pts {
        any = true;
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    if !any {
        return [0.0; 3];
    }
    [(min[0] + max[0]) * 0.5, (min[1] + max[1]) * 0.5, (min[2] + max[2]) * 0.5]
}
