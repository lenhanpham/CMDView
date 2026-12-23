//! Trạng thái ứng dụng `App` (đã gom thành các nhóm cấu trúc con gọn gàng) và các module chức năng.

pub(crate) mod dialogs;
mod events;
mod export_actions;
mod input;
mod ir_view;
mod loading;
mod menu;
mod molecule;
mod scene;
mod trajectory_view;
mod vibration_view;
mod windows;
#[cfg(test)]
mod tests;

pub(crate) use dialogs::{PendingTraj, TrajPrompt};
pub(crate) use windows::SubWindow;

use crate::chem::bonds::{Bond, Method};
use crate::chem::{Atom, PairGrid};
use crate::io::formats;
use crate::io::trajectory::{EnergyUnit, Trajectory};
use crate::io::vibrations::Vibrations;
use crate::render::Buffers;
use crate::ui::TextInput;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::Instant;
use winit::event::MouseButton;
use winit::keyboard::ModifiersState;
use winit::window::Window;

pub(crate) const MAX_ZOOM: f32 = 8.0;
pub(crate) const STRIDES: [usize; 7] = [1, 2, 5, 10, 50, 100, 500];

#[derive(Clone, Copy, PartialEq, Debug)]
pub(crate) enum Style {
    BallAndStick,
    Sphere,
    Stick,
}

struct Molecule {
    atoms: Vec<Atom>,
    bonds: Vec<Bond>,
    pairs: Vec<(usize, usize)>,
    pair_grid: PairGrid,
    file_bonds: formats::FileBonds,
    method: Method,
    cell: Option<[f64; 6]>,
    origin: [f32; 3],
    source_path: Option<PathBuf>,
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
    show_info: bool,
    projected: Vec<(f32, f32, f32, f32)>, // x, y, độ sâu, bán kính
    last_k: f32,
    last_size: (i32, i32),
}

struct TrajState {
    trajectory: Option<Trajectory>,
    trajectory_path: Option<PathBuf>,
    frame_buf: Vec<[f32; 3]>,
    step_label: Option<String>,
    current_step: usize,
    stride_idx: usize,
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
    want: bool,
}

struct IrWin {
    win: SubWindow,
    transmittance: bool,
    show_sticks: bool,
    show_grid: bool,
    want: bool,
}

struct VibState {
    vibrations: Option<Vibrations>,
    mode: Option<usize>,
    playing: bool,
    amp: f32,
    phase: f32,
    last_tick: Option<Instant>,
    vectors: bool,
    scale_factor: f32,
    scale_input: Option<TextInput>,
}

struct Dialogs {
    export_dpi: u32,
    export_prompt: Option<TextInput>,
    traj_prompt: Option<TrajPrompt>,
    error_prompt: Option<Vec<String>>,
}

struct InputState {
    mouse: (f32, f32),
    drag: Option<MouseButton>,
    moved: f32,
    mods: ModifiersState,
    last_bond_click: Option<(usize, Instant)>,
    pick: Vec<usize>,
}

pub(crate) struct App {
    window: Option<Rc<Window>>,
    surface: Option<softbuffer::Surface<Rc<Window>, Rc<Window>>>,
    buf: Buffers,
    message: String,
    mol: Molecule,
    view: ViewState,
    traj: TrajState,
    plot: PlotWin,
    vib_win: VibWin,
    ir: IrWin,
    vib: VibState,
    dialogs: Dialogs,
    input: InputState,
}

impl App {
    pub(crate) fn new() -> Self {
        let mut a = App {
            window: None,
            surface: None,
            buf: Buffers::default(),
            message: format!(
                "Drag and drop a coordinate file ({}) into the window",
                formats::supported_formats_label()
            ),
            mol: Molecule {
                atoms: vec![],
                bonds: vec![],
                pairs: vec![],
                pair_grid: PairGrid::default(),
                file_bonds: vec![],
                method: Method::Valence,
                cell: None,
                origin: [0.0; 3],
                source_path: None,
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
                show_info: false,
                projected: vec![],
                last_k: 1.0,
                last_size: (900, 700),
            },
            traj: TrajState {
                trajectory: None,
                trajectory_path: None,
                frame_buf: vec![],
                step_label: None,
                current_step: 0,
                stride_idx: 0,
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
                want: false,
            },
            ir: IrWin {
                win: SubWindow::new((680, 400)),
                transmittance: false,
                show_sticks: true,
                show_grid: true,
                want: false,
            },
            vib: VibState {
                vibrations: None,
                mode: None,
                playing: false,
                amp: 0.45,
                phase: 0.0,
                last_tick: None,
                vectors: false,
                scale_factor: 1.0,
                scale_input: None,
            },
            dialogs: Dialogs {
                export_dpi: 300,
                export_prompt: None,
                traj_prompt: None,
                error_prompt: None,
            },
            input: InputState {
                mouse: (0.0, 0.0),
                drag: None,
                moved: 0.0,
                mods: ModifiersState::empty(),
                last_bond_click: None,
                pick: vec![],
            },
        };
        a.reset();
        a
    }

    pub(crate) fn reset(&mut self) {
        self.view.rot = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        self.view.zoom = 1.0;
        self.view.pan = (0.0, 0.0);
        self.input.pick.clear();
    }
}
