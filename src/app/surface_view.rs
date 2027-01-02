//! Surfaces & Orbitals subwindow: Orbitals tab, Densities tab, Fields tab + grid arithmetic,
//! appearance presets, isovalue/opacity/color controls, scalar/computed ESP mapping,
//! background job progress bar, and active surfaces strip.

use super::{App, ColorTarget, SubWindow, SurfaceDrag, SurfaceTab, SurfaceTextField};
use crate::chem::basis::Spin;
use crate::chem::grid::{FieldKind, HARTREE_TO_EV};
use crate::chem::orbital_eval::GridQuality;
use crate::io::export;
use crate::render::Canvas;
use crate::surface::{
    ColormapKind, DisplayUnits, LobeMode, SurfacePreset, TransparencyMode, LOBE_PALETTES,
    SWATCH_COLORS,
};
use crate::ui::layout::{px, Rect};
use crate::ui::rect;
use crate::ui::widgets::{
    draw_button_ex, draw_button_state, draw_progress, draw_slider, draw_swatch, ToolbarButton,
    TooltipSpec,
};
use crate::ui::{ScrollbarGeometry, TextInput, VerticalScrollbar};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

const SCALE_A_CHOICES: [f32; 4] = [1.0, -1.0, 0.5, 2.0];
const SCALE_B_CHOICES: [f32; 4] = [-1.0, 1.0, -0.5, 0.5];

pub(crate) struct SurfaceLayout {
    pub(crate) tab_orb_r: Rect,
    pub(crate) tab_dens_r: Rect,
    pub(crate) tab_fields_r: Rect,
    pub(crate) load_r: Rect,
    pub(crate) add_surf_r: Rect,
    pub(crate) export_cube_r: Rect,

    pub(crate) fields_r: Rect,
    pub(crate) fields_list_top: i32,
    pub(crate) field_row_h: i32,
    pub(crate) mo_list_top: i32,
    pub(crate) mo_row_h: i32,

    pub(crate) arith_r: Rect,
    // Fields tab arithmetic controls
    pub(crate) diff_a_r: Rect,
    pub(crate) scale_a_r: Rect,
    pub(crate) diff_b_r: Rect,
    pub(crate) scale_b_r: Rect,
    pub(crate) build_diff_r: Rect,
    pub(crate) build_comb_r: Rect,
    // Orbitals & Densities tab bottom-left controls
    pub(crate) grid_q_r: [Rect; 3],
    pub(crate) spin_r: [Rect; 3],
    pub(crate) homo_btn_r: Rect,
    pub(crate) lumo_btn_r: Rect,
    pub(crate) ddiff_a_r: Rect,
    pub(crate) ddiff_b_r: Rect,
    pub(crate) ddiff_go_r: Rect,

    pub(crate) right_r: Rect,
    pub(crate) preset_r: [Rect; 8],
    pub(crate) iso_input_r: Rect,
    pub(crate) iso_minus_r: Rect,
    pub(crate) iso_plus_r: Rect,
    pub(crate) iso_slider_r: Rect,
    pub(crate) iso_lock_r: Rect,
    pub(crate) iso_suggest_r: Rect,
    pub(crate) iso_chip_r: [Rect; 4],
    pub(crate) lobe_r: [Rect; 3],
    pub(crate) layer_r: [Rect; 2],
    pub(crate) opacity_slider_r: Rect,
    pub(crate) gloss_slider_r: Rect,
    pub(crate) outline_btn_r: Rect,
    pub(crate) outline_slider_r: Rect,
    pub(crate) mesh_ov_r: Rect,
    pub(crate) flat_r: Rect,
    pub(crate) palette_r: [Rect; 6],
    pub(crate) pos_swatch_r: [Rect; 10],
    pub(crate) pos_pick_r: Rect,
    pub(crate) neg_swatch_r: [Rect; 10],
    pub(crate) neg_pick_r: Rect,

    pub(crate) map_div_y: i32,
    pub(crate) map_field_r: Rect,
    pub(crate) auto_esp_r: Rect,
    pub(crate) cmap_r: [Rect; 5],
    pub(crate) cmap_rev_r: Rect,
    pub(crate) map_min_r: Rect,
    pub(crate) map_max_r: Rect,
    pub(crate) map_auto_r: Rect,
    pub(crate) unit_r: [Rect; 3],
    pub(crate) recompute_esp_r: Rect,

    pub(crate) strip_r: Rect,
    pub(crate) job_cancel_r: Rect,
    pub(crate) job_bar_r: Rect,
}

impl App {
    pub(crate) fn toggle_surfaces(&mut self) {
        if !self.fields.has_any() {
            self.message = "No volumetric field loaded (drop a .cube, .fchk, or .molden file)".into();
            return;
        }
        self.surf_win.want = !self.surf_win.want;
        if self.surf_win.want {
            if self.fields.wavefunction.is_some() && self.fields.grids.is_empty() {
                self.surf_win.tab = SurfaceTab::Orbitals;
            }
            self.fields.ensure_default_surface(self.mol.origin);
        }
    }

    pub(crate) fn surface_window_title(&self) -> String {
        let nf = self.fields.grids.len();
        let ns = self.fields.surfaces.len();
        if let Some(wf) = &self.fields.wavefunction {
            format!("CMDView — Surfaces ({} MOs, {nf} fields, {ns} surfaces)", wf.orbitals.len())
        } else {
            format!("CMDView — Surfaces ({nf} fields, {ns} surfaces)")
        }
    }

    pub(crate) fn surface_layout(&self, w: i32, h: i32, scale: f32) -> SurfaceLayout {
        let m = px(10, scale);
        let bh = px(22, scale);
        let gap = px(6, scale);

        // Top toolbar: [Orbitals] [Densities] [Fields]  [Load Field...] [+ Surface] [Export Cube]
        let ty = px(8, scale);
        let tab_orb_r = (m, ty, px(72, scale), bh);
        let tab_dens_r = (tab_orb_r.0 + tab_orb_r.2 + px(4, scale), ty, px(78, scale), bh);
        let tab_fields_r = (tab_dens_r.0 + tab_dens_r.2 + px(4, scale), ty, px(64, scale), bh);
        let load_r = (tab_fields_r.0 + tab_fields_r.2 + gap * 2, ty, px(94, scale), bh);
        let add_surf_r = (load_r.0 + load_r.2 + gap, ty, px(80, scale), bh);
        let export_cube_r = (add_surf_r.0 + add_surf_r.2 + gap, ty, px(90, scale), bh);

        // Bottom active surfaces strip
        let strip_h = px(40, scale);
        let strip_r = (m, (h - strip_h - m).max(ty + bh + px(80, scale)), (w - 2 * m).max(100), strip_h);
        let cancel_w = px(58, scale);
        let job_cancel_r = (
            strip_r.0 + strip_r.2 - cancel_w - px(8, scale),
            strip_r.1 + (strip_h - bh) / 2,
            cancel_w,
            bh,
        );
        let bar_w = px(110, scale);
        let job_bar_r = (
            job_cancel_r.0 - bar_w - px(8, scale),
            strip_r.1 + (strip_h - px(10, scale)) / 2,
            bar_w,
            px(10, scale),
        );

        let body_top = ty + bh + px(8, scale);
        let body_h = (strip_r.1 - body_top - px(8, scale)).max(px(200, scale));

        // Left column: list + bottom card
        let left_w = px(286, scale).min((w - 3 * m) * 4 / 10).max(px(200, scale));
        let arith_h = px(136, scale).min(body_h / 2);
        let fields_h = (body_h - arith_h - px(8, scale)).max(px(80, scale));
        let fields_r = (m, body_top, left_w, fields_h);
        let fields_list_top = fields_r.1 + px(26, scale);
        let field_row_h = px(32, scale);
        let mo_list_top = fields_r.1 + px(42, scale);
        let mo_row_h = px(21, scale);

        let arith_r = (m, fields_r.1 + fields_h + px(8, scale), left_w, arith_h);
        let apad = px(8, scale);
        let ay0 = arith_r.1 + px(24, scale);
        let scale_w = px(52, scale);
        let field_btn_w = (left_w - 2 * apad - px(22, scale) - scale_w - gap).max(px(60, scale));
        let diff_a_r = (arith_r.0 + apad + px(22, scale), ay0, field_btn_w, bh);
        let scale_a_r = (diff_a_r.0 + diff_a_r.2 + gap, ay0, scale_w, bh);
        let ay1 = ay0 + bh + gap;
        let diff_b_r = (arith_r.0 + apad + px(22, scale), ay1, field_btn_w, bh);
        let scale_b_r = (diff_b_r.0 + diff_b_r.2 + gap, ay1, scale_w, bh);
        let ay2 = ay1 + bh + px(8, scale);
        let half_w = (left_w - 2 * apad - gap) / 2;
        let build_diff_r = (arith_r.0 + apad, ay2, half_w, bh);
        let build_comb_r = (build_diff_r.0 + half_w + gap, ay2, left_w - 2 * apad - half_w - gap, bh);

        // Orbitals/Densities bottom-left controls inside arith_r
        let q_lbl = px(40, scale);
        let q_area = (left_w - 2 * apad - q_lbl).max(px(120, scale));
        let qw = (q_area - 2 * px(4, scale)) / 3;
        let mut grid_q_r = [(0, 0, 0, 0); 3];
        let mut spin_r = [(0, 0, 0, 0); 3];
        for i in 0..3 {
            grid_q_r[i] = (arith_r.0 + apad + q_lbl + i as i32 * (qw + px(4, scale)), ay0, qw, bh);
            spin_r[i] = (arith_r.0 + apad + q_lbl + i as i32 * (qw + px(4, scale)), ay1, qw, bh);
        }
        let homo_btn_r = (arith_r.0 + apad, ay2, half_w, bh);
        let lumo_btn_r = (homo_btn_r.0 + half_w + gap, ay2, left_w - 2 * apad - half_w - gap, bh);

        let ddiff_a_r = (arith_r.0 + apad, ay1, half_w, bh);
        let ddiff_b_r = (ddiff_a_r.0 + half_w + gap, ay1, left_w - 2 * apad - half_w - gap, bh);
        let ddiff_go_r = (arith_r.0 + apad, ay2, left_w - 2 * apad, bh);

        // Right column: appearance & mapping inspector
        let rx = m + left_w + px(10, scale);
        let rw = (w - rx - m).max(px(300, scale));
        let right_r = (rx, body_top, rw, body_h);
        let ip = px(10, scale);
        let ix = rx + ip;
        let iw = (rw - 2 * ip).max(px(200, scale));
        let lbl_w = px(58, scale);
        let cx = ix + lbl_w;
        let cw = (iw - lbl_w).max(px(140, scale));

        let mut y = right_r.1 + px(26, scale);

        // Style presets: 2 rows of 4
        let pw = (iw - 3 * gap) / 4;
        let mut preset_r = [(0, 0, 0, 0); 8];
        for row in 0..2 {
            for col in 0..4 {
                preset_r[row * 4 + col] = (ix + col as i32 * (pw + gap), y, pw, bh);
            }
            y += bh + px(4, scale);
        }
        y += px(4, scale);

        // Isovalue row: [input] [-] [+] [slider ... ] [Lock] [Suggest]
        let iso_in_w = px(68, scale);
        let step_w = px(22, scale);
        let iso_input_r = (cx, y, iso_in_w, bh);
        let iso_minus_r = (iso_input_r.0 + iso_input_r.2 + px(4, scale), y, step_w, bh);
        let iso_plus_r = (iso_minus_r.0 + iso_minus_r.2 + px(3, scale), y, step_w, bh);
        let suggest_w = px(58, scale);
        let lock_w = px(50, scale);
        let iso_btn_gap = px(4, scale);
        let iso_suggest_r = (ix + iw - suggest_w, y, suggest_w, bh);
        let iso_lock_r = (iso_suggest_r.0 - iso_btn_gap - lock_w, y, lock_w, bh);
        let sl_x = iso_plus_r.0 + iso_plus_r.2 + gap;
        let iso_slider_r = (sl_x, y, (iso_lock_r.0 - gap - sl_x).max(px(48, scale)), bh);
        y += bh + px(4, scale);

        // Iso preset chips
        let chip_h = px(20, scale);
        let chip_w = (cw - 3 * px(4, scale)) / 4;
        let mut iso_chip_r = [(0, 0, 0, 0); 4];
        for c in 0..4 {
            iso_chip_r[c] = (cx + c as i32 * (chip_w + px(4, scale)), y, chip_w, chip_h);
        }
        y += chip_h + px(8, scale);

        // Lobes & Layers row
        let lobe_w = px(52, scale);
        let mut lobe_r = [(0, 0, 0, 0); 3];
        for i in 0..3 {
            lobe_r[i] = (cx + i as i32 * (lobe_w + px(4, scale)), y, lobe_w, bh);
        }
        let lay_w = px(48, scale);
        let lay_x0 = (ix + iw - 2 * lay_w - px(4, scale)).max(lobe_r[2].0 + lobe_r[2].2 + px(48, scale));
        let layer_r = [
            (lay_x0, y, lay_w, bh),
            (lay_x0 + lay_w + px(4, scale), y, lay_w, bh),
        ];
        y += bh + px(8, scale);

        // Opacity & Gloss sliders
        let val_w = px(42, scale);
        let opacity_slider_r = (cx + val_w, y, (cw - val_w).max(px(80, scale)), px(20, scale));
        y += px(24, scale);
        let gloss_slider_r = (cx + val_w, y, (cw - val_w).max(px(80, scale)), px(20, scale));
        y += px(26, scale);

        // Outline + Width slider + Mesh Overlay + Flat
        let outline_btn_r = (ix, y, px(64, scale), bh);
        let mesh_w = px(88, scale);
        let flat_w = px(46, scale);
        let flat_r = (ix + iw - flat_w, y, flat_w, bh);
        let mesh_ov_r = (flat_r.0 - gap - mesh_w, y, mesh_w, bh);
        let os_x = outline_btn_r.0 + outline_btn_r.2 + px(6, scale);
        let outline_slider_r = (os_x, y, (mesh_ov_r.0 - gap - os_x).max(px(50, scale)), bh);
        y += bh + px(8, scale);

        // Harmonious color palettes
        let pal_w = (cw - 5 * px(6, scale)) / 6;
        let mut palette_r = [(0, 0, 0, 0); 6];
        for i in 0..6 {
            palette_r[i] = (cx + i as i32 * (pal_w + px(6, scale)), y, pal_w, px(18, scale));
        }
        y += px(24, scale);

        // (+) and (-) Swatches + Color Wheel Picker buttons
        let sw_sz = px(16, scale);
        let sw_gap = px(5, scale);
        let pick_w = px(76, scale);
        let mut pos_swatch_r = [(0, 0, 0, 0); 10];
        let mut neg_swatch_r = [(0, 0, 0, 0); 10];
        for i in 0..10 {
            pos_swatch_r[i] = (cx + i as i32 * (sw_sz + sw_gap), y + px(3, scale), sw_sz, sw_sz);
        }
        let pos_pick_r = (ix + iw - pick_w, y, pick_w, bh);
        y += bh + px(4, scale);
        for i in 0..10 {
            neg_swatch_r[i] = (cx + i as i32 * (sw_sz + sw_gap), y + px(3, scale), sw_sz, sw_sz);
        }
        let neg_pick_r = (ix + iw - pick_w, y, pick_w, bh);
        y += bh + px(6, scale);

        // Scalar Mapping section
        let map_div_y = y;
        y += px(22, scale);

        let esp_w = px(92, scale);
        let auto_esp_r = (ix + iw - esp_w, y, esp_w, bh);
        let map_field_r = (cx, y, (auto_esp_r.0 - gap - cx).max(px(80, scale)), bh);
        y += bh + px(6, scale);

        // Colormap + Reverse
        let rev_w = px(44, scale);
        let cmap_rev_r = (ix + iw - rev_w, y, rev_w, bh);
        let cmap_area = (cmap_rev_r.0 - gap - cx).max(px(120, scale));
        let cm_w = (cmap_area - 4 * px(4, scale)) / 5;
        let mut cmap_r = [(0, 0, 0, 0); 5];
        for i in 0..5 {
            cmap_r[i] = (cx + i as i32 * (cm_w + px(4, scale)), y, cm_w, bh);
        }
        y += bh + px(6, scale);

        // Range min..max + Auto +/-
        let rng_w = px(74, scale);
        let map_min_r = (cx, y, rng_w, bh);
        let map_max_r = (map_min_r.0 + rng_w + px(18, scale), y, rng_w, bh);
        let map_auto_r = (map_max_r.0 + rng_w + gap, y, px(66, scale), bh);
        y += bh + px(6, scale);

        // Units
        let u_w = px(64, scale);
        let mut unit_r = [(0, 0, 0, 0); 3];
        for i in 0..3 {
            unit_r[i] = (cx + i as i32 * (u_w + px(6, scale)), y, u_w, bh);
        }
        y += bh + px(6, scale);
        let recompute_esp_r = (cx, y, px(126, scale), bh);

        SurfaceLayout {
            tab_orb_r,
            tab_dens_r,
            tab_fields_r,
            load_r,
            add_surf_r,
            export_cube_r,
            fields_r,
            fields_list_top,
            field_row_h,
            mo_list_top,
            mo_row_h,
            arith_r,
            diff_a_r,
            scale_a_r,
            diff_b_r,
            scale_b_r,
            build_diff_r,
            build_comb_r,
            grid_q_r,
            spin_r,
            homo_btn_r,
            lumo_btn_r,
            ddiff_a_r,
            ddiff_b_r,
            ddiff_go_r,
            right_r,
            preset_r,
            iso_input_r,
            iso_minus_r,
            iso_plus_r,
            iso_slider_r,
            iso_lock_r,
            iso_suggest_r,
            iso_chip_r,
            lobe_r,
            layer_r,
            opacity_slider_r,
            gloss_slider_r,
            outline_btn_r,
            outline_slider_r,
            mesh_ov_r,
            flat_r,
            palette_r,
            pos_swatch_r,
            pos_pick_r,
            neg_swatch_r,
            neg_pick_r,
            map_div_y,
            map_field_r,
            auto_esp_r,
            cmap_r,
            cmap_rev_r,
            map_min_r,
            map_max_r,
            map_auto_r,
            unit_r,
            recompute_esp_r,
            strip_r,
            job_cancel_r,
            job_bar_r,
        }
    }

    pub(crate) fn show_recompute_esp_button(&self) -> bool {
        self.fields.can_compute_wavefunction_esp()
            && self.fields.active_surface().is_some_and(|s| s.esp_stale)
    }

    pub(crate) fn surface_toolbar_buttons(&self, lay: &SurfaceLayout) -> Vec<ToolbarButton<'static>> {
        let has_wf = self.fields.wavefunction.is_some();
        let has_field = self.fields.selected_field.is_some();
        let has_exportable_field = self
            .fields
            .selected_field
            .and_then(|fi| self.fields.grids.get(fi))
            .is_some_and(|g| self.fields.is_grid_current(g));
        let has_surf = self.fields.selected_surface.is_some();
        let mut btns = vec![
            ToolbarButton {
                rect: lay.tab_orb_r,
                label: "Orbitals",
                active: self.surf_win.tab == SurfaceTab::Orbitals,
                enabled: has_wf,
                tooltip: TooltipSpec {
                    title: if has_wf { "Molecular Orbitals" } else { "Orbitals (no wavefunction)" },
                    shortcut: "1",
                    desc: if has_wf {
                        "Browse and compute molecular orbitals from the loaded fchk / molden file."
                    } else {
                        "Load an .fchk / .fch or .molden file to compute orbitals on demand."
                    },
                },
            },
            ToolbarButton {
                rect: lay.tab_dens_r,
                label: "Densities",
                active: self.surf_win.tab == SurfaceTab::Densities,
                enabled: has_wf,
                tooltip: TooltipSpec {
                    title: if has_wf { "Wavefunction Densities" } else { "Densities (no wavefunction)" },
                    shortcut: "2",
                    desc: if has_wf {
                        "Compute total, spin, post-SCF (CI/MP2/CC), and difference densities."
                    } else {
                        "Load an .fchk / .fch or .molden file to compute wavefunction densities."
                    },
                },
            },
            ToolbarButton {
                rect: lay.tab_fields_r,
                label: "Fields",
                active: self.surf_win.tab == SurfaceTab::Fields,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Volumetric Fields",
                    shortcut: "3",
                    desc: "Manage loaded/computed scalar grids and build linear combinations.",
                },
            },
            ToolbarButton {
                rect: lay.load_r,
                label: "Load Field...",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Load volumetric / wavefunction file",
                    shortcut: "L",
                    desc: "Open or attach a .cube, .fchk, or .molden file (matching geometry attaches).",
                },
            },
            ToolbarButton {
                rect: lay.add_surf_r,
                label: "+ Surface",
                active: false,
                enabled: has_field,
                tooltip: TooltipSpec {
                    title: "Add surface",
                    shortcut: "+",
                    desc: "Add another simultaneous isosurface for the selected field.",
                },
            },
            ToolbarButton {
                rect: lay.export_cube_r,
                label: "Export Cube",
                active: false,
                enabled: has_exportable_field,
                tooltip: TooltipSpec {
                    title: "Export Cube file",
                    shortcut: "E",
                    desc: "Save the selected field (computed orbital, density, or difference) as .cube.",
                },
            },
            ToolbarButton {
                rect: lay.iso_lock_r,
                label: if self.fields.iso_locked { "Locked" } else { "Lock" },
                active: self.fields.iso_locked,
                enabled: has_surf,
                tooltip: TooltipSpec {
                    title: if self.fields.iso_locked {
                        "Unlock isovalue"
                    } else {
                        "Lock isovalue"
                    },
                    shortcut: "K",
                    desc: if has_surf {
                        "Freeze the isovalue and slider across orbitals and fields for direct visual comparison."
                    } else {
                        "Select or plot a surface first to lock its isovalue."
                    },
                },
            },
            ToolbarButton {
                rect: lay.iso_suggest_r,
                label: "Suggest",
                active: false,
                enabled: has_surf && !self.fields.iso_locked,
                tooltip: TooltipSpec {
                    title: "Suggest optimal isovalue",
                    shortcut: "S",
                    desc: if !has_surf {
                        "Select or plot a surface first to estimate an optimal isovalue."
                    } else if self.fields.iso_locked {
                        "Unlock isovalue first to apply an auto-suggested value."
                    } else {
                        "Auto-estimate an optimal isovalue for the active field (85% enclosed |psi|^2 for MOs, 0.001 e/bohr^3 vdW density, 60% integrated |dRho|, 0.78 ELF, or vacuum-relative potential)."
                    },
                },
            },
            ToolbarButton {
                rect: lay.pos_pick_r,
                label: "   Pick",
                active: self.color_win.target == Some(ColorTarget::SurfacePos),
                enabled: has_surf,
                tooltip: TooltipSpec {
                    title: "Pick (+) lobe color",
                    shortcut: "",
                    desc: if has_surf {
                        "Open the continuous color wheel picker to choose any positive lobe color with live preview."
                    } else {
                        "Select or plot a surface first to customize its (+) lobe color."
                    },
                },
            },
            ToolbarButton {
                rect: lay.neg_pick_r,
                label: "   Pick",
                active: self.color_win.target == Some(ColorTarget::SurfaceNeg),
                enabled: has_surf,
                tooltip: TooltipSpec {
                    title: "Pick (-) lobe color",
                    shortcut: "",
                    desc: if has_surf {
                        "Open the continuous color wheel picker to choose any negative lobe color with live preview."
                    } else {
                        "Select or plot a surface first to customize its (-) lobe color."
                    },
                },
            },
        ];
        if self.show_recompute_esp_button() {
            btns.push(ToolbarButton {
                rect: lay.recompute_esp_r,
                label: "Recompute ESP",
                active: false,
                enabled: true,
                tooltip: TooltipSpec {
                    title: "Recompute ESP",
                    shortcut: "",
                    desc: "ESP colouring needs recomputing after the isovalue change.",
                },
            });
        }
        btns
    }

    pub(crate) fn surface_toolbar_enabled_mask(&self) -> Vec<bool> {
        let has_wf = self.fields.wavefunction.is_some();
        let has_field = self.fields.selected_field.is_some();
        let has_exportable_field = self
            .fields
            .selected_field
            .and_then(|fi| self.fields.grids.get(fi))
            .is_some_and(|g| self.fields.is_grid_current(g));
        let has_surf = self.fields.selected_surface.is_some();
        let mut mask = vec![
            has_wf,
            has_wf,
            true,
            true,
            has_field,
            has_exportable_field,
            has_surf,
            has_surf && !self.fields.iso_locked,
            has_surf,
            has_surf,
        ];
        if self.show_recompute_esp_button() {
            mask.push(true);
        }
        mask
    }

    pub(crate) fn trigger_surface_toolbar(&mut self, idx: usize) -> bool {
        match idx {
            0 => {
                if self.fields.wavefunction.is_some() {
                    self.surf_win.tab = SurfaceTab::Orbitals;
                    return true;
                }
                false
            }
            1 => {
                if self.fields.wavefunction.is_some() {
                    self.surf_win.tab = SurfaceTab::Densities;
                    return true;
                }
                false
            }
            2 => {
                self.surf_win.tab = SurfaceTab::Fields;
                true
            }
            3 => {
                let picked = export::pick_open_field_path(self.mol.source_path.as_deref());
                self.note_native_dialog_closed();
                if let Some(path) = picked {
                    self.open(&path);
                    if self.fields.has_any() {
                        self.surf_win.want = true;
                    }
                }
                true
            }
            4 => {
                if let Some(fi) = self.fields.selected_field {
                    let _ = self.fields.create_surface_for_field(fi, self.mol.origin);
                    self.surf_win.active_input = None;
                    return true;
                }
                false
            }
            5 => {
                if self.fields.selected_field.is_some() {
                    self.export_active_cube();
                    return true;
                }
                false
            }
            6 => {
                if self.fields.selected_surface.is_some() {
                    let next = !self.fields.iso_locked;
                    self.fields.set_iso_locked(next);
                    if next {
                        if matches!(self.surf_win.active_input, Some((SurfaceTextField::Iso, _))) {
                            self.surf_win.active_input = None;
                        }
                        if self.surf_win.drag == Some(SurfaceDrag::Iso) {
                            self.surf_win.drag = None;
                            self.flush_pending_iso_rebuild();
                        }
                    }
                    self.message = if self.fields.iso_locked {
                        let iso = self.fields.active_surface().map_or(0.0, |s| s.iso);
                        format!("Isovalue locked at {}", fmt_iso(iso))
                    } else {
                        "Isovalue unlocked (auto-suggest enabled when switching fields)".into()
                    };
                    return true;
                }
                false
            }
            7 => {
                if let Some((_iso, note)) = self.fields.suggest_active_iso(self.mol.origin) {
                    self.surf_win.active_input = None;
                    self.message = note;
                    return true;
                }
                false
            }
            8 => self.open_surface_color_picker(ColorTarget::SurfacePos),
            9 => self.open_surface_color_picker(ColorTarget::SurfaceNeg),
            10 => {
                if self.show_recompute_esp_button()
                    && let Some(si) = self.fields.selected_surface
                    && self.fields.request_computed_esp(si, false, self.mol.origin)
                {
                    self.surf_win.win.btn_focus = None;
                    self.surf_win.win.tooltip.clear();
                    self.message = "Recomputing ESP on surface...".into();
                    return true;
                }
                false
            }
            _ => false,
        }
    }

    fn surface_list_vis_rows(lay: &SurfaceLayout, tab: SurfaceTab, scale: f32) -> usize {
        match tab {
            SurfaceTab::Orbitals => {
                let avail = (lay.fields_r.1 + lay.fields_r.3 - lay.mo_list_top - px(4, scale)).max(0);
                (avail / lay.mo_row_h.max(1)).max(1) as usize
            }
            SurfaceTab::Densities | SurfaceTab::Fields => {
                let avail = (lay.fields_r.1 + lay.fields_r.3 - lay.fields_list_top - px(4, scale)).max(0);
                (avail / lay.field_row_h.max(1)).max(1) as usize
            }
        }
    }

    pub(crate) fn surface_visible_list_rows(&self) -> usize {
        let (w, h) = self.surf_win.win.size;
        let scale = self.surf_win.win.scale();
        let lay = self.surface_layout(w, h, scale);
        Self::surface_list_vis_rows(&lay, self.surf_win.tab, scale)
    }

    fn active_surface_pills(&self, lay: &SurfaceLayout, scale: f32) -> Vec<(usize, Rect, Rect, Rect)> {
        let mut out = Vec::new();
        let pad = px(6, scale);
        let ph = px(26, scale);
        let py = lay.strip_r.1 + (lay.strip_r.3 - ph) / 2;
        let mut x = lay.strip_r.0 + pad;
        let right_reserve = if self.fields.active_job.is_some() {
            px(290, scale)
        } else {
            px(82, scale)
        };
        let max_x = lay.strip_r.0 + lay.strip_r.2 - right_reserve;
        let vis_w = px(22, scale);
        let del_w = px(20, scale);
        let font_px = 11.5 * scale;
        for (idx, surf) in self.fields.surfaces.iter().enumerate() {
            let fname = self
                .fields
                .grids
                .get(surf.field_idx)
                .map_or("Field", |g| g.label.as_str());
            let short: String = fname.chars().take(14).collect();
            let map_tag = if surf.mapped_computed_esp {
                " -> ESP"
            } else if surf.mapped_field.is_some() {
                " -> Map"
            } else {
                ""
            };
            let txt = format!("{short} ({:.4}){map_tag}", surf.iso);
            let tw = Canvas::measure_text_ui(&txt, font_px, false);
            let pw = (vis_w + tw + del_w + px(14, scale)).min(px(210, scale));
            if x + pw > max_x && !out.is_empty() {
                break;
            }
            let pill_r = (x, py, pw, ph);
            let vis_r = (x + px(3, scale), py + px(3, scale), vis_w - px(2, scale), ph - px(6, scale));
            let del_r = (x + pw - del_w - px(3, scale), py + px(3, scale), del_w, ph - px(6, scale));
            out.push((idx, pill_r, vis_r, del_r));
            x += pw + px(6, scale);
        }
        out
    }

    pub(crate) fn draw_surfaces(&mut self) {
        let Some(mut surf) = self.surf_win.win.surface.take() else {
            return;
        };
        let win = self.surf_win.win.window.clone();
        if let Some(sz) = SubWindow::render_into(win.as_ref(), &mut surf, |canvas, scale| {
            self.paint_surfaces(canvas, scale);
        }) {
            self.surf_win.win.size = sz;
        }
        self.surf_win.win.surface = Some(surf);
    }

    pub(crate) fn paint_surfaces(&self, canvas: &mut Canvas, scale: f32) {
        let lay = self.surface_layout(canvas.w, canvas.h, scale);
        let m = self.surf_win.win.mouse;
        let btns = self.surface_toolbar_buttons(&lay);

        canvas.rect(0, 0, canvas.w, canvas.h, 0xf8fafc, 0xf8fafc, 1.0);

        // Left column depends on active tab
        match self.surf_win.tab {
            SurfaceTab::Orbitals => self.paint_orbitals_left(canvas, &lay, m, scale),
            SurfaceTab::Densities => self.paint_densities_left(canvas, &lay, m, scale),
            SurfaceTab::Fields => self.paint_fields_left(canvas, &lay, m, scale),
        }

        // Right card: Appearance & Mapping Inspector
        self.paint_inspector_right(canvas, &lay, m, scale);

        // Bottom active surfaces strip + job progress
        self.paint_bottom_strip(canvas, &lay, m, scale);

        // Toolbar buttons (top bar + Iso Lock/Suggest + Color Wheel Pick buttons) painted over panel cards
        self.surf_win.win.paint_toolbar(canvas, &btns[..10], scale);
        if let Some(btn) = btns.get(10) {
            let hovered = self.surf_win.win.btn_hover == Some(10)
                || self.surf_win.win.btn_focus == Some(10);
            draw_button_ex(canvas, btn.rect, btn.label, btn.active, hovered, scale);
        }

        // Live color chips inside the (+) and (-) color picker buttons
        let surf_opt = self.fields.active_surface();
        let has_surf = surf_opt.is_some();
        let cur_pos = surf_opt.map_or(0x2563eb, |s| s.appearance.pos_color);
        let cur_neg = surf_opt.map_or(0xdc2626, |s| s.appearance.neg_color);
        draw_picker_chip(canvas, lay.pos_pick_r, cur_pos, has_surf, scale);
        draw_picker_chip(canvas, lay.neg_pick_r, cur_neg, has_surf, scale);

        // Toolbar tooltips on top
        self.surf_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
    }

    fn paint_orbitals_left(&self, canvas: &mut Canvas, lay: &SurfaceLayout, m: (f32, f32), scale: f32) {
        canvas.rounded_rect(lay.fields_r.0, lay.fields_r.1, lay.fields_r.2, lay.fields_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        let Some(wf) = &self.fields.wavefunction else {
            canvas.text_ui(lay.fields_r.0 + px(10, scale), lay.fields_r.1 + px(18, scale), "No wavefunction loaded.", 0x64748b, 11.5 * scale, false, 1.0);
            return;
        };
        let filtered = self.fields.filtered_mo_indices(self.surf_win.spin_filter);
        let hdr = format!("Orbitals ({} / {} BF)", filtered.len(), wf.nbf);
        canvas.text_ui(lay.fields_r.0 + px(10, scale), lay.fields_r.1 + px(13, scale), &hdr, 0x0f172a, 12.0 * scale, true, 1.0);

        // Table header row
        let hy = lay.fields_r.1 + px(30, scale);
        let x0 = lay.fields_r.0 + px(8, scale);
        canvas.text_ui(x0, hy, "#", 0x64748b, 10.5 * scale, true, 1.0);
        canvas.text_ui(x0 + px(34, scale), hy, "Sym", 0x64748b, 10.5 * scale, true, 1.0);
        canvas.text_ui(x0 + px(92, scale), hy, "E (eV)", 0x64748b, 10.5 * scale, true, 1.0);
        canvas.text_ui(x0 + px(162, scale), hy, "Occ", 0x64748b, 10.5 * scale, true, 1.0);
        canvas.text_ui(x0 + px(214, scale), hy, "Tag", 0x64748b, 10.5 * scale, true, 1.0);

        let homo_idx = wf.alpha_homo_index();
        let lumo_idx = homo_idx.and_then(|h| {
            wf.orbitals
                .iter()
                .enumerate()
                .skip(h + 1)
                .find(|(_, o)| o.spin == Spin::Alpha)
                .map(|(i, _)| i)
        });

        let vis_rows = Self::surface_list_vis_rows(lay, SurfaceTab::Orbitals, scale);
        let sb = VerticalScrollbar::layout_in_card(
            lay.fields_r,
            lay.mo_list_top,
            scale,
            filtered.len(),
            vis_rows,
            self.surf_win.mo_scroll,
        );
        let row_w = if let Some(g) = sb {
            (g.track_r.0 - lay.fields_r.0 - px(8, scale)).max(px(60, scale))
        } else {
            lay.fields_r.2 - px(8, scale)
        };
        let max_scroll = filtered.len().saturating_sub(vis_rows);
        let start = self.surf_win.mo_scroll.min(max_scroll);
        let end = (start + vis_rows).min(filtered.len());
        for (row_i, &mo_idx) in filtered[start..end].iter().enumerate() {
            let mo = &wf.orbitals[mo_idx];
            let ry = lay.mo_list_top + row_i as i32 * lay.mo_row_h;
            let rr = (lay.fields_r.0 + px(4, scale), ry, row_w, lay.mo_row_h - px(2, scale));
            let selected = self.surf_win.selected_mo == Some(mo_idx);
            let hovered = self.surf_win.hover_mo == Some(mo_idx);
            let (bg, bd, fg) = if selected {
                (0x2563eb, 0x2563eb, 0xffffff)
            } else if hovered {
                (0xdbeafe, 0x93c5fd, 0x1e40af)
            } else if mo.occ.abs() > 0.01 {
                (0xf8fafc, 0xf1f5f9, 0x1f2937)
            } else {
                (0xffffff, 0xffffff, 0x64748b)
            };
            canvas.rounded_rect(rr.0, rr.1, rr.2, rr.3, 3.0 * scale, bg, bd, 1.0);
            let cy = rr.1 + rr.3 / 2;
            let num_s = if wf.unrestricted {
                format!("{}{}", mo.index_1based, mo.spin.tag())
            } else {
                format!("{}", mo.index_1based)
            };
            canvas.text_ui(x0, cy, &num_s, fg, 10.8 * scale, selected, 1.0);
            let sym_s = if mo.sym.is_empty() { "-" } else { mo.sym.as_str() };
            let sym_fit = truncate_ui(sym_s, px(54, scale), 10.5 * scale, false);
            canvas.text_ui(x0 + px(34, scale), cy, &sym_fit, fg, 10.5 * scale, false, 1.0);
            let e_ev = mo.energy_eh * HARTREE_TO_EV;
            canvas.text_ui(x0 + px(92, scale), cy, &format!("{e_ev:7.2}"), fg, 10.5 * scale, false, 1.0);
            canvas.text_ui(x0 + px(162, scale), cy, &format!("{:.2}", mo.occ), fg, 10.5 * scale, false, 1.0);

            let tag = if Some(mo_idx) == homo_idx {
                "HOMO"
            } else if Some(mo_idx) == lumo_idx {
                "LUMO"
            } else {
                ""
            };
            if !tag.is_empty() {
                let tag_col = if selected {
                    0xfef08a
                } else if tag == "HOMO" {
                    0x2563eb
                } else {
                    0xd97706
                };
                canvas.text_ui(x0 + px(214, scale), cy, tag, tag_col, 10.0 * scale, true, 1.0);
            }
        }
        if let Some(geom) = sb {
            VerticalScrollbar::paint(
                canvas,
                geom,
                m,
                self.surf_win.drag == Some(SurfaceDrag::ListScroll),
                scale,
            );
        }

        // Bottom-left card: Grid Quality, Spin Filter, Quick HOMO/LUMO buttons
        canvas.rounded_rect(lay.arith_r.0, lay.arith_r.1, lay.arith_r.2, lay.arith_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.arith_r.1 + px(13, scale), "Evaluation Settings", 0x0f172a, 11.5 * scale, true, 1.0);

        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.grid_q_r[0].1 + lay.grid_q_r[0].3 / 2, "Grid:", 0x475569, 11.0 * scale, true, 1.0);
        for (i, &q) in GridQuality::ALL.iter().enumerate() {
            draw_button_state(canvas, lay.grid_q_r[i], q.label(), self.fields.grid_quality == q, rect::contains(lay.grid_q_r[i], m), true, scale);
        }

        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.spin_r[0].1 + lay.spin_r[0].3 / 2, "Spin:", 0x475569, 11.0 * scale, true, 1.0);
        let spin_opts = [(None, "All"), (Some(Spin::Alpha), "Alpha"), (Some(Spin::Beta), "Beta")];
        for (i, &(sp, lbl)) in spin_opts.iter().enumerate() {
            let enabled = wf.unrestricted || i == 0;
            draw_button_state(canvas, lay.spin_r[i], lbl, self.surf_win.spin_filter == sp, rect::contains(lay.spin_r[i], m), enabled, scale);
        }

        draw_button_state(canvas, lay.homo_btn_r, "Plot HOMO", false, rect::contains(lay.homo_btn_r, m), homo_idx.is_some(), scale);
        draw_button_state(canvas, lay.lumo_btn_r, "Plot LUMO", false, rect::contains(lay.lumo_btn_r, m), lumo_idx.is_some(), scale);
    }

    fn paint_densities_left(&self, canvas: &mut Canvas, lay: &SurfaceLayout, m: (f32, f32), scale: f32) {
        canvas.rounded_rect(lay.fields_r.0, lay.fields_r.1, lay.fields_r.2, lay.fields_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        let opts = self.fields.density_options();
        let hdr = format!("Wavefunction Densities ({})", opts.len());
        canvas.text_ui(lay.fields_r.0 + px(10, scale), lay.fields_r.1 + px(13, scale), &hdr, 0x0f172a, 12.0 * scale, true, 1.0);

        let vis_rows = Self::surface_list_vis_rows(lay, SurfaceTab::Densities, scale);
        let sb = VerticalScrollbar::layout_in_card(
            lay.fields_r,
            lay.fields_list_top,
            scale,
            opts.len(),
            vis_rows,
            self.surf_win.dens_scroll,
        );
        let row_w = if let Some(g) = sb {
            (g.track_r.0 - lay.fields_r.0 - px(9, scale)).max(px(60, scale))
        } else {
            lay.fields_r.2 - px(10, scale)
        };
        let max_scroll = opts.len().saturating_sub(vis_rows);
        let start = self.surf_win.dens_scroll.min(max_scroll);
        let end = (start + vis_rows).min(opts.len());
        for (row_i, (opt_idx, (_, lbl))) in opts.iter().enumerate().skip(start).take(end - start).enumerate() {
            let ry = lay.fields_list_top + row_i as i32 * lay.field_row_h;
            let rr = (lay.fields_r.0 + px(5, scale), ry, row_w, lay.field_row_h - px(3, scale));
            let hovered = self.surf_win.hover_dens == Some(opt_idx);
            let (bg, bd, fg) = if hovered {
                (0xdbeafe, 0x93c5fd, 0x1e40af)
            } else {
                (0xf8fafc, 0xe2e8f0, 0x1f2937)
            };
            canvas.rounded_rect(rr.0, rr.1, rr.2, rr.3, 4.0 * scale, bg, bd, 1.0);
            let fit = truncate_ui(lbl, rr.2 - px(16, scale), 11.5 * scale, true);
            canvas.text_ui(rr.0 + px(8, scale), rr.1 + rr.3 / 2, &fit, fg, 11.5 * scale, true, 1.0);
        }
        if let Some(geom) = sb {
            VerticalScrollbar::paint(
                canvas,
                geom,
                m,
                self.surf_win.drag == Some(SurfaceDrag::ListScroll),
                scale,
            );
        }

        // Bottom-left card: Grid Quality + Density Matrix Difference (when >= 2 matrices in fchk)
        canvas.rounded_rect(lay.arith_r.0, lay.arith_r.1, lay.arith_r.2, lay.arith_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.arith_r.1 + px(13, scale), "Grid & Matrix Difference", 0x0f172a, 11.5 * scale, true, 1.0);

        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.grid_q_r[0].1 + lay.grid_q_r[0].3 / 2, "Grid:", 0x475569, 11.0 * scale, true, 1.0);
        for (i, &q) in GridQuality::ALL.iter().enumerate() {
            draw_button_state(canvas, lay.grid_q_r[i], q.label(), self.fields.grid_quality == q, rect::contains(lay.grid_q_r[i], m), true, scale);
        }

        let dms = self.fields.wavefunction.as_ref().map(|wf| wf.densities.as_slice()).unwrap_or(&[]);
        let has_2_dm = dms.len() >= 2;
        let lbl_a = dms.get(self.fields.dens_diff_a).map_or("Density A", |d| d.label.as_str());
        let lbl_b = dms.get(self.fields.dens_diff_b).map_or("Density B", |d| d.label.as_str());
        let fa = truncate_ui(lbl_a, lay.ddiff_a_r.2 - px(8, scale), 10.5 * scale, false);
        let fb = truncate_ui(lbl_b, lay.ddiff_b_r.2 - px(8, scale), 10.5 * scale, false);
        draw_button_state(canvas, lay.ddiff_a_r, &fa, false, rect::contains(lay.ddiff_a_r, m), has_2_dm, scale);
        draw_button_state(canvas, lay.ddiff_b_r, &fb, false, rect::contains(lay.ddiff_b_r, m), has_2_dm, scale);
        draw_button_state(canvas, lay.ddiff_go_r, "Compute Density Diff (A - B)", false, rect::contains(lay.ddiff_go_r, m), has_2_dm, scale);
    }

    fn paint_fields_left(&self, canvas: &mut Canvas, lay: &SurfaceLayout, m: (f32, f32), scale: f32) {
        canvas.rounded_rect(lay.fields_r.0, lay.fields_r.1, lay.fields_r.2, lay.fields_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        let hdr = format!("Loaded Fields ({})", self.fields.grids.len());
        canvas.text_ui(lay.fields_r.0 + px(10, scale), lay.fields_r.1 + px(13, scale), &hdr, 0x0f172a, 12.0 * scale, true, 1.0);

        let vis_rows = Self::surface_list_vis_rows(lay, SurfaceTab::Fields, scale);
        let sb = VerticalScrollbar::layout_in_card(
            lay.fields_r,
            lay.fields_list_top,
            scale,
            self.fields.grids.len(),
            vis_rows,
            self.surf_win.field_scroll,
        );
        let row_w = if let Some(g) = sb {
            (g.track_r.0 - lay.fields_r.0 - px(9, scale)).max(px(60, scale))
        } else {
            lay.fields_r.2 - px(10, scale)
        };
        if self.fields.grids.is_empty() {
            canvas.text_ui(
                lay.fields_r.0 + px(10, scale),
                lay.fields_list_top + px(10, scale),
                "No loaded fields. Click Load Field... to open a file.",
                0x64748b,
                11.0 * scale,
                false,
                1.0,
            );
        } else {
            let max_scroll = self.fields.grids.len().saturating_sub(vis_rows);
            let start = self.surf_win.field_scroll.min(max_scroll);
            let end = (start + vis_rows).min(self.fields.grids.len());
            for (row_i, fi) in (start..end).enumerate() {
                let g = &self.fields.grids[fi];
                let ry = lay.fields_list_top + row_i as i32 * lay.field_row_h;
                let rr = (lay.fields_r.0 + px(5, scale), ry, row_w, lay.field_row_h - px(3, scale));
                let del_r = field_row_delete_rect(rr, scale);
                let selected = self.fields.selected_field == Some(fi);
                let hovered = self.surf_win.hover_field == Some(fi);
                let (bg, bd, fg, sub_fg) = if selected {
                    (0x2563eb, 0x2563eb, 0xffffff, 0xdbeafe)
                } else if hovered {
                    (0xdbeafe, 0x93c5fd, 0x1e40af, 0x3b82f6)
                } else {
                    (0xf8fafc, 0xe2e8f0, 0x1f2937, 0x64748b)
                };
                canvas.rounded_rect(rr.0, rr.1, rr.2, rr.3, 4.0 * scale, bg, bd, 1.0);

                let tag = g.kind.short_tag();
                let tag_w = px(32, scale);
                let tag_bg = if selected { 0x1d4ed8 } else { 0xe2e8f0 };
                let tag_fg = if selected { 0xffffff } else { 0x334155 };
                canvas.rounded_rect(rr.0 + px(5, scale), rr.1 + px(5, scale), tag_w, px(18, scale), 3.0 * scale, tag_bg, tag_bg, 1.0);
                let tw = Canvas::measure_text_ui(tag, 10.0 * scale, true);
                canvas.text_ui(rr.0 + px(5, scale) + (tag_w - tw) / 2, rr.1 + px(14, scale), tag, tag_fg, 10.0 * scale, true, 1.0);

                let tx = rr.0 + px(42, scale);
                let max_lbl_w = (del_r.0 - tx - px(6, scale)).max(px(40, scale));
                let name = truncate_ui(&g.label, max_lbl_w, 11.5 * scale, true);
                canvas.text_ui(tx, rr.1 + px(9, scale), &name, fg, 11.5 * scale, true, 1.0);
                let meta = format!("{}x{}x{}  [{:.3} .. {:.3}]", g.dims[0], g.dims[1], g.dims[2], g.min_val, g.max_val);
                let meta_s = truncate_ui(&meta, max_lbl_w, 9.8 * scale, false);
                canvas.text_ui(tx, rr.1 + px(21, scale), &meta_s, sub_fg, 9.8 * scale, false, 1.0);

                draw_button_state(canvas, del_r, "x", false, rect::contains(del_r, m), true, scale);
            }
        }
        if let Some(geom) = sb {
            VerticalScrollbar::paint(
                canvas,
                geom,
                m,
                self.surf_win.drag == Some(SurfaceDrag::ListScroll),
                scale,
            );
        }

        // Field Arithmetic card
        canvas.rounded_rect(lay.arith_r.0, lay.arith_r.1, lay.arith_r.2, lay.arith_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.arith_r.1 + px(13, scale), "Field Arithmetic (aA + bB)", 0x0f172a, 11.5 * scale, true, 1.0);
        let has_2 = self.fields.grids.len() >= 2;
        let has_1 = !self.fields.grids.is_empty();
        let name_a = self.fields.diff_a.and_then(|i| self.fields.grids.get(i)).map_or("None", |g| g.label.as_str());
        let name_b = self.fields.diff_b.and_then(|i| self.fields.grids.get(i)).map_or("None", |g| g.label.as_str());
        let lbl_a = truncate_ui(name_a, lay.diff_a_r.2 - px(10, scale), 11.0 * scale, false);
        let lbl_b = truncate_ui(name_b, lay.diff_b_r.2 - px(10, scale), 11.0 * scale, false);
        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.diff_a_r.1 + lay.diff_a_r.3 / 2, "A:", 0x475569, 11.5 * scale, true, 1.0);
        draw_button_state(canvas, lay.diff_a_r, &lbl_a, false, rect::contains(lay.diff_a_r, m), has_1, scale);
        draw_button_state(canvas, lay.scale_a_r, &format!("{:+.1}x", self.fields.diff_scale_a), false, rect::contains(lay.scale_a_r, m), has_1, scale);

        canvas.text_ui(lay.arith_r.0 + px(10, scale), lay.diff_b_r.1 + lay.diff_b_r.3 / 2, "B:", 0x475569, 11.5 * scale, true, 1.0);
        draw_button_state(canvas, lay.diff_b_r, &lbl_b, false, rect::contains(lay.diff_b_r, m), has_2, scale);
        draw_button_state(canvas, lay.scale_b_r, &format!("{:+.1}x", self.fields.diff_scale_b), false, rect::contains(lay.scale_b_r, m), has_2, scale);

        draw_button_state(canvas, lay.build_diff_r, "Build A - B", false, rect::contains(lay.build_diff_r, m), has_2, scale);
        draw_button_state(canvas, lay.build_comb_r, "Build aA + bB", false, rect::contains(lay.build_comb_r, m), has_2, scale);
    }

    fn paint_inspector_right(&self, canvas: &mut Canvas, lay: &SurfaceLayout, m: (f32, f32), scale: f32) {
        canvas.rounded_rect(lay.right_r.0, lay.right_r.1, lay.right_r.2, lay.right_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        canvas.text_ui(lay.right_r.0 + px(10, scale), lay.right_r.1 + px(13, scale), "Surface Appearance", 0x0f172a, 12.0 * scale, true, 1.0);

        let surf_opt = self.fields.active_surface();
        let has_surf = surf_opt.is_some();

        for (i, &preset) in SurfacePreset::ALL.iter().enumerate() {
            let active = surf_opt.is_some_and(|s| s.appearance.preset == preset);
            draw_button_state(canvas, lay.preset_r[i], preset.label(), active, rect::contains(lay.preset_r[i], m), has_surf, scale);
        }

        let lbl_x = lay.right_r.0 + px(10, scale);
        let lbl_px = 11.5 * scale;

        // Isovalue row
        let iso_editable = has_surf && !self.fields.iso_locked;
        canvas.text_ui(lbl_x, lay.iso_input_r.1 + lay.iso_input_r.3 / 2, "Iso:", 0x334155, lbl_px, true, 1.0);
        if iso_editable {
            if let Some((SurfaceTextField::Iso, inp)) = &self.surf_win.active_input {
                inp.paint(canvas, lay.iso_input_r, scale);
            } else {
                let iso_str = surf_opt.map_or_else(|| "-".into(), |s| fmt_iso(s.iso));
                draw_input_box(canvas, lay.iso_input_r, &iso_str, true, scale);
            }
        } else {
            let iso_str = surf_opt.map_or_else(|| "-".into(), |s| fmt_iso(s.iso));
            draw_input_box(canvas, lay.iso_input_r, &iso_str, false, scale);
        }
        draw_button_state(canvas, lay.iso_minus_r, "-", false, iso_editable && rect::contains(lay.iso_minus_r, m), iso_editable, scale);
        draw_button_state(canvas, lay.iso_plus_r, "+", false, iso_editable && rect::contains(lay.iso_plus_r, m), iso_editable, scale);
        let iso_t = self.active_iso_slider_pos();
        draw_slider(
            canvas,
            lay.iso_slider_r,
            iso_t,
            iso_editable && (rect::contains(lay.iso_slider_r, m) || self.surf_win.drag == Some(SurfaceDrag::Iso)),
            iso_editable,
            scale,
        );

        let kind = surf_opt
            .and_then(|s| self.fields.grids.get(s.field_idx))
            .map_or(FieldKind::Orbital, |g| g.kind);
        for (i, &val) in kind.iso_presets().iter().take(4).enumerate() {
            let active = surf_opt.is_some_and(|s| (s.iso - val).abs() / val.max(1e-6) < 0.05);
            draw_button_state(
                canvas,
                lay.iso_chip_r[i],
                &fmt_iso(val),
                active,
                iso_editable && rect::contains(lay.iso_chip_r[i], m),
                iso_editable,
                scale,
            );
        }

        // Lobes & Layers
        canvas.text_ui(lbl_x, lay.lobe_r[0].1 + lay.lobe_r[0].3 / 2, "Lobes:", 0x334155, lbl_px, true, 1.0);
        let lobe_modes = [LobeMode::Both, LobeMode::PositiveOnly, LobeMode::NegativeOnly];
        for (i, &lm) in lobe_modes.iter().enumerate() {
            let active = surf_opt.is_some_and(|s| s.appearance.lobe_mode == lm);
            draw_button_state(canvas, lay.lobe_r[i], lm.label(), active, rect::contains(lay.lobe_r[i], m), has_surf, scale);
        }
        canvas.text_ui(lay.layer_r[0].0 - px(46, scale), lay.layer_r[0].1 + lay.layer_r[0].3 / 2, "Layers:", 0x334155, lbl_px, true, 1.0);
        let layer_modes = [TransparencyMode::FrontLayer, TransparencyMode::AllLayers];
        for (i, &tm) in layer_modes.iter().enumerate() {
            let active = surf_opt.is_some_and(|s| s.appearance.layer_mode == tm);
            draw_button_state(canvas, lay.layer_r[i], tm.label(), active, rect::contains(lay.layer_r[i], m), has_surf, scale);
        }

        // Opacity & Gloss
        let opacity = surf_opt.map_or(1.0, |s| s.appearance.opacity);
        let gloss = surf_opt.map_or(0.4, |s| s.appearance.specular);
        canvas.text_ui(lbl_x, lay.opacity_slider_r.1 + lay.opacity_slider_r.3 / 2, "Opacity:", 0x334155, lbl_px, true, 1.0);
        canvas.text_ui(lay.opacity_slider_r.0 - px(38, scale), lay.opacity_slider_r.1 + lay.opacity_slider_r.3 / 2, &format!("{:.0}%", opacity * 100.0), 0x475569, 11.0 * scale, false, 1.0);
        draw_slider(canvas, lay.opacity_slider_r, ((opacity - 0.05) / 0.95).clamp(0.0, 1.0), rect::contains(lay.opacity_slider_r, m) || self.surf_win.drag == Some(SurfaceDrag::Opacity), has_surf, scale);

        canvas.text_ui(lbl_x, lay.gloss_slider_r.1 + lay.gloss_slider_r.3 / 2, "Gloss:", 0x334155, lbl_px, true, 1.0);
        canvas.text_ui(lay.gloss_slider_r.0 - px(38, scale), lay.gloss_slider_r.1 + lay.gloss_slider_r.3 / 2, &format!("{:.0}%", gloss * 100.0), 0x475569, 11.0 * scale, false, 1.0);
        draw_slider(canvas, lay.gloss_slider_r, gloss.clamp(0.0, 1.0), rect::contains(lay.gloss_slider_r, m) || self.surf_win.drag == Some(SurfaceDrag::Gloss), has_surf, scale);

        // Outline + Width + Mesh Overlay + Flat
        let outline_on = surf_opt.is_some_and(|s| s.appearance.outline);
        let outline_w = surf_opt.map_or(1.5, |s| s.appearance.outline_width);
        let mesh_ov = surf_opt.is_some_and(|s| s.appearance.mesh_overlay);
        let flat = surf_opt.is_some_and(|s| s.appearance.flat_shading);
        draw_button_state(canvas, lay.outline_btn_r, "Outline", outline_on, rect::contains(lay.outline_btn_r, m), has_surf, scale);
        draw_slider(canvas, lay.outline_slider_r, ((outline_w - 0.8) / 2.7).clamp(0.0, 1.0), rect::contains(lay.outline_slider_r, m) || self.surf_win.drag == Some(SurfaceDrag::OutlineWidth), has_surf && outline_on, scale);
        draw_button_state(canvas, lay.mesh_ov_r, "Mesh Overlay", mesh_ov, rect::contains(lay.mesh_ov_r, m), has_surf, scale);
        draw_button_state(canvas, lay.flat_r, "Flat", flat, rect::contains(lay.flat_r, m), has_surf, scale);

        // Palettes & Swatches
        canvas.text_ui(lbl_x, lay.palette_r[0].1 + lay.palette_r[0].3 / 2, "Palettes:", 0x334155, lbl_px, true, 1.0);
        let cur_pos = surf_opt.map_or(0x2563eb, |s| s.appearance.pos_color);
        let cur_neg = surf_opt.map_or(0xdc2626, |s| s.appearance.neg_color);
        for (i, &(_, pc, nc)) in LOBE_PALETTES.iter().take(6).enumerate() {
            let r = lay.palette_r[i];
            let sel = has_surf && cur_pos == pc && cur_neg == nc;
            let hov = rect::contains(r, m);
            let hw = r.2 / 2;
            if sel {
                let b = px(2, scale).max(1);
                canvas.rounded_rect(r.0 - b, r.1 - b, r.2 + 2 * b, r.3 + 2 * b, 5.0 * scale, 0x2563eb, 0x2563eb, 1.0);
            } else if hov {
                let b = px(1, scale).max(1);
                canvas.rounded_rect(r.0 - b, r.1 - b, r.2 + 2 * b, r.3 + 2 * b, 4.5 * scale, 0x93c5fd, 0x93c5fd, 1.0);
            }
            canvas.rounded_rect(r.0, r.1, hw, r.3, 3.0 * scale, pc, 0x64748b, 1.0);
            canvas.rounded_rect(r.0 + hw, r.1, r.2 - hw, r.3, 3.0 * scale, nc, 0x64748b, 1.0);
        }

        canvas.text_ui(lbl_x, lay.pos_pick_r.1 + lay.pos_pick_r.3 / 2, "(+) Color:", 0x334155, 11.0 * scale, true, 1.0);
        for (i, &col) in SWATCH_COLORS.iter().take(10).enumerate() {
            draw_swatch(canvas, lay.pos_swatch_r[i], col, has_surf && cur_pos == col, rect::contains(lay.pos_swatch_r[i], m), scale);
        }

        canvas.text_ui(lbl_x, lay.neg_pick_r.1 + lay.neg_pick_r.3 / 2, "(-) Color:", 0x334155, 11.0 * scale, true, 1.0);
        for (i, &col) in SWATCH_COLORS.iter().take(10).enumerate() {
            draw_swatch(canvas, lay.neg_swatch_r[i], col, has_surf && cur_neg == col, rect::contains(lay.neg_swatch_r[i], m), scale);
        }

        // Scalar Mapping section
        canvas.line_2d(
            ((lay.right_r.0 + px(10, scale)) as f32, lay.map_div_y as f32),
            ((lay.right_r.0 + lay.right_r.2 - px(10, scale)) as f32, lay.map_div_y as f32),
            1.0,
            0xe2e8f0,
        );
        canvas.text_ui(lbl_x, lay.map_div_y + px(12, scale), "Scalar Property Mapping (ESP / Spin / Custom)", 0x0f172a, 11.5 * scale, true, 1.0);

        let is_mapped = surf_opt.is_some_and(|s| s.is_mapped());
        let map_lbl = if surf_opt.is_some_and(|s| s.mapped_computed_esp) {
            "Computed ESP (wavefunction)".to_string()
        } else {
            surf_opt
                .and_then(|s| s.mapped_field)
                .and_then(|mi| self.fields.grids.get(mi))
                .map_or_else(
                    || "None (click to cycle)".to_string(),
                    |g| truncate_ui(&g.label, lay.map_field_r.2 - px(12, scale), 11.5 * scale, false),
                )
        };
        let can_wf_esp = self.fields.can_compute_wavefunction_esp();
        let can_cycle_map = has_surf && (is_mapped || self.fields.grids.len() >= 2 || can_wf_esp);
        canvas.text_ui(lbl_x, lay.map_field_r.1 + lay.map_field_r.3 / 2, "Map:", 0x334155, lbl_px, true, 1.0);
        draw_button_state(canvas, lay.map_field_r, &map_lbl, is_mapped, rect::contains(lay.map_field_r, m), can_cycle_map, scale);

        let has_esp_cube = self.find_potential_field().is_some();
        let esp_btn_lbl = if has_esp_cube { "Auto ESP" } else { "Compute ESP" };
        draw_button_state(
            canvas,
            lay.auto_esp_r,
            esp_btn_lbl,
            surf_opt.is_some_and(|s| s.mapped_computed_esp),
            rect::contains(lay.auto_esp_r, m),
            has_surf && (has_esp_cube || can_wf_esp),
            scale,
        );

        canvas.text_ui(lbl_x, lay.cmap_r[0].1 + lay.cmap_r[0].3 / 2, "Palette:", 0x334155, lbl_px, true, 1.0);
        for (i, &cm) in ColormapKind::ALL.iter().enumerate() {
            let active = is_mapped && surf_opt.is_some_and(|s| s.appearance.colormap == cm);
            draw_button_state(canvas, lay.cmap_r[i], cm.label(), active, rect::contains(lay.cmap_r[i], m), is_mapped, scale);
        }
        let rev_on = is_mapped && surf_opt.is_some_and(|s| s.appearance.colormap_reverse);
        draw_button_state(canvas, lay.cmap_rev_r, "Rev", rev_on, rect::contains(lay.cmap_rev_r, m), is_mapped, scale);

        canvas.text_ui(lbl_x, lay.map_min_r.1 + lay.map_min_r.3 / 2, "Range:", 0x334155, lbl_px, true, 1.0);
        let unit = surf_opt.map_or(DisplayUnits::AtomicUnits, |s| s.appearance.map_units);
        let native_ev = surf_opt
            .and_then(|s| s.mapped_field)
            .and_then(|mi| self.fields.grids.get(mi))
            .is_some_and(|g| g.native_ev);
        let fac = unit.factor_from_native(native_ev);
        let vmin = surf_opt.map_or(-0.05, |s| s.appearance.map_min * fac);
        let vmax = surf_opt.map_or(0.05, |s| s.appearance.map_max * fac);
        if let Some((SurfaceTextField::MapMin, inp)) = &self.surf_win.active_input {
            inp.paint(canvas, lay.map_min_r, scale);
        } else {
            draw_input_box(canvas, lay.map_min_r, &format!("{vmin:.4}"), is_mapped, scale);
        }
        canvas.text_ui(lay.map_min_r.0 + lay.map_min_r.2 + px(4, scale), lay.map_min_r.1 + lay.map_min_r.3 / 2, "..", 0x64748b, 11.5 * scale, false, 1.0);
        if let Some((SurfaceTextField::MapMax, inp)) = &self.surf_win.active_input {
            inp.paint(canvas, lay.map_max_r, scale);
        } else {
            draw_input_box(canvas, lay.map_max_r, &format!("{vmax:.4}"), is_mapped, scale);
        }
        draw_button_state(canvas, lay.map_auto_r, "Auto +/-", false, rect::contains(lay.map_auto_r, m), is_mapped, scale);

        canvas.text_ui(lbl_x, lay.unit_r[0].1 + lay.unit_r[0].3 / 2, "Units:", 0x334155, lbl_px, true, 1.0);
        for (i, &u) in DisplayUnits::ALL.iter().enumerate() {
            let active = is_mapped && unit == u;
            draw_button_state(canvas, lay.unit_r[i], u.label(), active, rect::contains(lay.unit_r[i], m), is_mapped, scale);
        }
    }

    fn paint_bottom_strip(&self, canvas: &mut Canvas, lay: &SurfaceLayout, m: (f32, f32), scale: f32) {
        canvas.rounded_rect(lay.strip_r.0, lay.strip_r.1, lay.strip_r.2, lay.strip_r.3, 6.0 * scale, 0xffffff, 0xcbd5e1, 1.0);
        let pills = self.active_surface_pills(lay, scale);
        if pills.is_empty() && self.fields.active_job.is_none() {
            let hint = if self.fields.wavefunction.is_some() {
                "Click an orbital or density on the left to compute and plot a surface."
            } else {
                "No active surfaces. Click a field above or press + Surface."
            };
            canvas.text_ui(lay.strip_r.0 + px(12, scale), lay.strip_r.1 + lay.strip_r.3 / 2, hint, 0x64748b, 11.5 * scale, false, 1.0);
        } else {
            for &(idx, pill_r, vis_r, del_r) in &pills {
                let surf = &self.fields.surfaces[idx];
                let selected = self.fields.selected_surface == Some(idx);
                let hov = rect::contains(pill_r, m);
                let (bg, bd, fg) = if selected {
                    (0x2563eb, 0x2563eb, 0xffffff)
                } else if hov {
                    (0xdbeafe, 0x93c5fd, 0x1e40af)
                } else {
                    (0xf3f4f6, 0xcbd5e1, 0x1f2937)
                };
                canvas.rounded_rect(pill_r.0, pill_r.1, pill_r.2, pill_r.3, 4.0 * scale, bg, bd, 1.0);

                let vis_lbl = if surf.visible { "On" } else { "Off" };
                draw_button_state(canvas, vis_r, vis_lbl, surf.visible && !selected, rect::contains(vis_r, m), true, scale);

                let fname = self.fields.grids.get(surf.field_idx).map_or("Field", |g| g.label.as_str());
                let short: String = fname.chars().take(14).collect();
                let map_tag = if surf.mapped_computed_esp {
                    " -> ESP"
                } else if surf.mapped_field.is_some() {
                    " -> Map"
                } else {
                    ""
                };
                let txt = format!("{short} ({:.4}){map_tag}", surf.iso);
                let txt_fit = truncate_ui(&txt, del_r.0 - vis_r.0 - vis_r.2 - px(8, scale), 11.0 * scale, selected);
                canvas.text_ui(vis_r.0 + vis_r.2 + px(5, scale), pill_r.1 + pill_r.3 / 2, &txt_fit, fg, 11.0 * scale, selected, 1.0);

                draw_button_state(canvas, del_r, "x", false, rect::contains(del_r, m), true, scale);
            }
        }

        if let Some(job) = &self.fields.active_job {
            let pct = (job.progress_frac() * 100.0).round() as u32;
            let jtxt = truncate_ui(&format!("{} ({pct}%)", job.label), px(150, scale), 10.5 * scale, true);
            let tw = Canvas::measure_text_ui(&jtxt, 10.5 * scale, true);
            canvas.text_ui(lay.job_bar_r.0 - tw - px(8, scale), lay.strip_r.1 + lay.strip_r.3 / 2, &jtxt, 0x1e40af, 10.5 * scale, true, 1.0);
            draw_progress(canvas, lay.job_bar_r, job.progress_frac(), scale);
            draw_button_state(canvas, lay.job_cancel_r, "Cancel", false, rect::contains(lay.job_cancel_r, m), true, scale);
        } else {
            let total_tris: usize = self.fields.surfaces.iter().filter(|s| s.visible).map(|s| s.total_triangles()).sum();
            let tri_lbl = if total_tris >= 1000 {
                format!("{:.1}k tris", total_tris as f32 / 1000.0)
            } else {
                format!("{total_tris} tris")
            };
            let tw = Canvas::measure_text_ui(&tri_lbl, 11.0 * scale, false);
            canvas.text_ui(lay.strip_r.0 + lay.strip_r.2 - tw - px(10, scale), lay.strip_r.1 + lay.strip_r.3 / 2, &tri_lbl, 0x64748b, 11.0 * scale, false, 1.0);
        }
    }

    pub(crate) fn find_potential_field(&self) -> Option<usize> {
        self.fields.grids.iter().position(|g| g.kind == FieldKind::Potential)
    }

    pub(crate) fn surface_mouse_move(&mut self) -> bool {
        let (w, h) = self.surf_win.win.size;
        let scale = self.surf_win.win.scale();
        let lay = self.surface_layout(w, h, scale);
        let pt = self.surf_win.win.mouse;

        if let Some(drag) = self.surf_win.drag {
            if drag == SurfaceDrag::ListScroll {
                self.apply_surface_list_scroll_drag(&lay, scale, pt.1);
            } else {
                self.apply_surface_slider(drag, &lay, pt.0);
            }
            return true;
        }

        if let Some((kind, mut inp)) = self.surf_win.active_input.take() {
            let r = self.surface_input_rect(kind, &lay);
            let dragged = inp.mouse_move(pt.0, r.0, scale);
            self.surf_win.active_input = Some((kind, inp));
            if dragged {
                return true;
            }
        }

        let btns = self.surface_toolbar_buttons(&lay);
        let mut changed = self.surf_win.win.update_toolbar_hover_at(&btns, Instant::now());

        let active_sb = self.active_list_scrollbar(&lay, scale);
        let over_sb = active_sb.is_some_and(|g| rect::contains(g.track_r, pt));

        let vis_rows = Self::surface_list_vis_rows(&lay, self.surf_win.tab, scale);
        match self.surf_win.tab {
            SurfaceTab::Orbitals => {
                let filtered = self.fields.filtered_mo_indices(self.surf_win.spin_filter);
                let max_scroll = filtered.len().saturating_sub(vis_rows);
                self.surf_win.mo_scroll = self.surf_win.mo_scroll.min(max_scroll);
                let new_hov = if !over_sb && rect::contains(lay.fields_r, pt) && pt.1 >= lay.mo_list_top as f32 {
                    let row = ((pt.1 as i32 - lay.mo_list_top) / lay.mo_row_h.max(1)) as usize;
                    (row < vis_rows)
                        .then(|| filtered.get(self.surf_win.mo_scroll + row).copied())
                        .flatten()
                } else {
                    None
                };
                if new_hov != self.surf_win.hover_mo {
                    self.surf_win.hover_mo = new_hov;
                    changed = true;
                }
            }
            SurfaceTab::Densities => {
                let n = self.fields.density_options().len();
                let max_scroll = n.saturating_sub(vis_rows);
                self.surf_win.dens_scroll = self.surf_win.dens_scroll.min(max_scroll);
                let new_hov = if !over_sb && rect::contains(lay.fields_r, pt) && pt.1 >= lay.fields_list_top as f32 {
                    let row = ((pt.1 as i32 - lay.fields_list_top) / lay.field_row_h.max(1)) as usize;
                    let idx = self.surf_win.dens_scroll + row;
                    (row < vis_rows && idx < n).then_some(idx)
                } else {
                    None
                };
                if new_hov != self.surf_win.hover_dens {
                    self.surf_win.hover_dens = new_hov;
                    changed = true;
                }
            }
            SurfaceTab::Fields => {
                let n = self.fields.grids.len();
                let max_scroll = n.saturating_sub(vis_rows);
                self.surf_win.field_scroll = self.surf_win.field_scroll.min(max_scroll);
                let new_hov = if !over_sb && rect::contains(lay.fields_r, pt) && pt.1 >= lay.fields_list_top as f32 {
                    let row = ((pt.1 as i32 - lay.fields_list_top) / lay.field_row_h.max(1)) as usize;
                    let idx = self.surf_win.field_scroll + row;
                    (row < vis_rows && idx < n).then_some(idx)
                } else {
                    None
                };
                if new_hov != self.surf_win.hover_field {
                    self.surf_win.hover_field = new_hov;
                    changed = true;
                }
            }
        }
        changed || over_sb || rect::contains(lay.right_r, pt) || rect::contains(lay.arith_r, pt) || rect::contains(lay.strip_r, pt)
    }

    pub(crate) fn surface_mouse_down(&mut self) -> bool {
        let (w, h) = self.surf_win.win.size;
        let scale = self.surf_win.win.scale();
        let lay = self.surface_layout(w, h, scale);
        let pt = self.surf_win.win.mouse;

        if let Some((kind, _)) = self.surf_win.active_input {
            let r = self.surface_input_rect(kind, &lay);
            if rect::contains(r, pt) {
                if let Some((_, inp)) = &mut self.surf_win.active_input {
                    inp.mouse_down(pt.0, r.0, scale, false);
                }
                return true;
            }
            self.commit_surface_input();
        }

        // Toolbar buttons
        let btns = self.surface_toolbar_buttons(&lay);
        for (i, b) in btns.iter().enumerate() {
            if rect::contains(b.rect, pt) {
                if b.enabled {
                    self.surf_win.win.btn_focus = None;
                    return self.trigger_surface_toolbar(i);
                }
                return false;
            }
        }

        // Cancel running job button
        if self.fields.active_job.is_some() && rect::contains(lay.job_cancel_r, pt) {
            self.fields.cancel_user_job();
            self.message = "Cancelled surface computation".into();
            return true;
        }

        // Left list scrollbar thumb drag or track jump (checked before row selection)
        if let Some(geom) = self.active_list_scrollbar(&lay, scale) {
            let mut sb_state = self.surf_win.scrollbar;
            let scroll = match self.surf_win.tab {
                SurfaceTab::Orbitals => &mut self.surf_win.mo_scroll,
                SurfaceTab::Densities => &mut self.surf_win.dens_scroll,
                SurfaceTab::Fields => &mut self.surf_win.field_scroll,
            };
            if VerticalScrollbar::mouse_down(geom, pt, &mut sb_state, scroll) {
                self.surf_win.scrollbar = sb_state;
                self.surf_win.drag = Some(SurfaceDrag::ListScroll);
                return true;
            }
        }

        // Left column interaction by tab
        let vis_rows = Self::surface_list_vis_rows(&lay, self.surf_win.tab, scale);
        match self.surf_win.tab {
            SurfaceTab::Orbitals => {
                if rect::contains(lay.fields_r, pt) && pt.1 >= lay.mo_list_top as f32 {
                    let filtered = self.fields.filtered_mo_indices(self.surf_win.spin_filter);
                    let max_scroll = filtered.len().saturating_sub(vis_rows);
                    self.surf_win.mo_scroll = self.surf_win.mo_scroll.min(max_scroll);
                    let row = ((pt.1 as i32 - lay.mo_list_top) / lay.mo_row_h.max(1)) as usize;
                    if row < vis_rows
                        && let Some(&mo_idx) = filtered.get(self.surf_win.mo_scroll + row)
                    {
                        self.surf_win.selected_mo = Some(mo_idx);
                        let add = self.input.mods.control_key();
                        self.fields.request_orbital(mo_idx, add, self.mol.origin);
                        return true;
                    }
                }
                for (i, &q) in GridQuality::ALL.iter().enumerate() {
                    if rect::contains(lay.grid_q_r[i], pt) {
                        self.fields.grid_quality = q;
                        return true;
                    }
                }
                let unrestricted = self.fields.wavefunction.as_ref().is_some_and(|w| w.unrestricted);
                let spin_opts = [None, Some(Spin::Alpha), Some(Spin::Beta)];
                for (i, &sp) in spin_opts.iter().enumerate() {
                    if (unrestricted || i == 0) && rect::contains(lay.spin_r[i], pt) {
                        self.surf_win.spin_filter = sp;
                        self.surf_win.mo_scroll = 0;
                        return true;
                    }
                }
                if rect::contains(lay.homo_btn_r, pt) {
                    if let Some(h) = self.fields.wavefunction.as_ref().and_then(|w| w.alpha_homo_index()) {
                        self.surf_win.selected_mo = Some(h);
                        self.fields.request_orbital(h, self.input.mods.control_key(), self.mol.origin);
                        return true;
                    }
                }
                if rect::contains(lay.lumo_btn_r, pt) {
                    let lumo = self.fields.wavefunction.as_ref().and_then(|w| {
                        let h = w.alpha_homo_index()?;
                        w.orbitals.iter().enumerate().skip(h + 1).find(|(_, o)| o.spin == Spin::Alpha).map(|(i, _)| i)
                    });
                    if let Some(l) = lumo {
                        self.surf_win.selected_mo = Some(l);
                        self.fields.request_orbital(l, self.input.mods.control_key(), self.mol.origin);
                        return true;
                    }
                }
            }
            SurfaceTab::Densities => {
                if rect::contains(lay.fields_r, pt) && pt.1 >= lay.fields_list_top as f32 {
                    let opts = self.fields.density_options();
                    let max_scroll = opts.len().saturating_sub(vis_rows);
                    self.surf_win.dens_scroll = self.surf_win.dens_scroll.min(max_scroll);
                    let row = ((pt.1 as i32 - lay.fields_list_top) / lay.field_row_h.max(1)) as usize;
                    if row < vis_rows
                        && let Some(&(opt, _)) = opts.get(self.surf_win.dens_scroll + row)
                    {
                        self.fields.request_density(opt, self.input.mods.control_key(), self.mol.origin);
                        return true;
                    }
                }
                for (i, &q) in GridQuality::ALL.iter().enumerate() {
                    if rect::contains(lay.grid_q_r[i], pt) {
                        self.fields.grid_quality = q;
                        return true;
                    }
                }
                let n_dm = self.fields.wavefunction.as_ref().map_or(0, |w| w.densities.len());
                if n_dm >= 2 {
                    if rect::contains(lay.ddiff_a_r, pt) {
                        self.fields.dens_diff_a = (self.fields.dens_diff_a + 1) % n_dm;
                        return true;
                    }
                    if rect::contains(lay.ddiff_b_r, pt) {
                        self.fields.dens_diff_b = (self.fields.dens_diff_b + 1) % n_dm;
                        return true;
                    }
                    if rect::contains(lay.ddiff_go_r, pt) {
                        self.fields.request_density_matrix_diff(self.fields.dens_diff_a, self.fields.dens_diff_b, self.mol.origin);
                        return true;
                    }
                }
            }
            SurfaceTab::Fields => {
                if rect::contains(lay.fields_r, pt) && pt.1 >= lay.fields_list_top as f32 {
                    let row = ((pt.1 as i32 - lay.fields_list_top) / lay.field_row_h.max(1)) as usize;
                    let max_scroll = self.fields.grids.len().saturating_sub(vis_rows);
                    self.surf_win.field_scroll = self.surf_win.field_scroll.min(max_scroll);
                    let idx = self.surf_win.field_scroll + row;
                    if row < vis_rows && idx < self.fields.grids.len() {
                        let del_r = self.field_row_del_rect(&lay, scale, row);
                        if rect::contains(del_r, pt) {
                            return self.remove_loaded_field(idx);
                        }
                        self.fields.selected_field = Some(idx);
                        if self.input.mods.control_key() || self.fields.surfaces.is_empty() {
                            let _ = self.fields.create_surface_for_field(idx, self.mol.origin);
                        } else if let Some(si) = self.fields.selected_surface {
                            self.fields.switch_surface_to_field(si, idx, self.mol.origin);
                        }
                        return true;
                    }
                }
                if !self.fields.grids.is_empty() {
                    let n = self.fields.grids.len();
                    if rect::contains(lay.diff_a_r, pt) {
                        self.fields.diff_a = Some(self.fields.diff_a.map_or(0, |i| (i + 1) % n));
                        return true;
                    }
                    if rect::contains(lay.scale_a_r, pt) {
                        let cur = SCALE_A_CHOICES.iter().position(|&v| (v - self.fields.diff_scale_a).abs() < 1e-4).unwrap_or(0);
                        self.fields.diff_scale_a = SCALE_A_CHOICES[(cur + 1) % SCALE_A_CHOICES.len()];
                        return true;
                    }
                    if n >= 2 {
                        if rect::contains(lay.diff_b_r, pt) {
                            self.fields.diff_b = Some(self.fields.diff_b.map_or(1 % n, |i| (i + 1) % n));
                            return true;
                        }
                        if rect::contains(lay.scale_b_r, pt) {
                            let cur = SCALE_B_CHOICES.iter().position(|&v| (v - self.fields.diff_scale_b).abs() < 1e-4).unwrap_or(0);
                            self.fields.diff_scale_b = SCALE_B_CHOICES[(cur + 1) % SCALE_B_CHOICES.len()];
                            return true;
                        }
                        if rect::contains(lay.build_diff_r, pt) {
                            if let (Some(a), Some(b)) = (self.fields.diff_a, self.fields.diff_b) {
                                if let Some(ni) = self.fields.build_difference_field(a, b, 1.0, -1.0, self.mol.origin) {
                                    self.message = format!("Created difference field: {}", self.fields.grids[ni].label);
                                    return true;
                                }
                            }
                        }
                        if rect::contains(lay.build_comb_r, pt) {
                            if let (Some(a), Some(b)) = (self.fields.diff_a, self.fields.diff_b) {
                                if let Some(ni) = self.fields.build_difference_field(a, b, self.fields.diff_scale_a, self.fields.diff_scale_b, self.mol.origin) {
                                    self.message = format!("Created combined field: {}", self.fields.grids[ni].label);
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }

        // Bottom active surfaces strip
        let pills = self.active_surface_pills(&lay, scale);
        for (idx, pill_r, vis_r, del_r) in pills {
            if rect::contains(del_r, pt) {
                self.fields.remove_surface(idx);
                return true;
            }
            if rect::contains(vis_r, pt) {
                if let Some(s) = self.fields.surfaces.get_mut(idx) {
                    s.visible = !s.visible;
                }
                return true;
            }
            if rect::contains(pill_r, pt) {
                self.fields.selected_surface = Some(idx);
                if let Some(s) = self.fields.surfaces.get(idx) {
                    self.fields.selected_field = Some(s.field_idx);
                }
                return true;
            }
        }

        // Right inspector controls
        let Some(si) = self.fields.selected_surface else {
            return false;
        };

        for (i, &preset) in SurfacePreset::ALL.iter().enumerate() {
            if rect::contains(lay.preset_r[i], pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.apply_preset(preset);
                }
                return true;
            }
        }

        if !self.fields.iso_locked {
            if rect::contains(lay.iso_input_r, pt) {
                let txt = self.fields.surfaces.get(si).map_or_else(String::new, |s| fmt_iso(s.iso));
                let mut inp = TextInput::new_selected(txt, true, 12);
                inp.mouse_down(pt.0, lay.iso_input_r.0, scale, true);
                self.surf_win.active_input = Some((SurfaceTextField::Iso, inp));
                return true;
            }
            if rect::contains(lay.iso_minus_r, pt) {
                self.step_active_iso(0.8);
                return true;
            }
            if rect::contains(lay.iso_plus_r, pt) {
                self.step_active_iso(1.25);
                return true;
            }
            if rect::contains(lay.iso_slider_r, pt) {
                self.surf_win.drag = Some(SurfaceDrag::Iso);
                self.apply_surface_slider(SurfaceDrag::Iso, &lay, pt.0);
                return true;
            }
            let kind = self.fields.surfaces.get(si).and_then(|s| self.fields.grids.get(s.field_idx)).map_or(FieldKind::Orbital, |g| g.kind);
            for (i, &val) in kind.iso_presets().iter().take(4).enumerate() {
                if rect::contains(lay.iso_chip_r[i], pt) {
                    if let Some(s) = self.fields.surfaces.get_mut(si) {
                        s.iso = val;
                    }
                    self.fields.rebuild_surface(si, self.mol.origin);
                    return true;
                }
            }
        }

        let lobe_modes = [LobeMode::Both, LobeMode::PositiveOnly, LobeMode::NegativeOnly];
        for (i, &lm) in lobe_modes.iter().enumerate() {
            if rect::contains(lay.lobe_r[i], pt) {
                self.fields.set_lobe_mode(si, lm, self.mol.origin);
                return true;
            }
        }
        let layer_modes = [TransparencyMode::FrontLayer, TransparencyMode::AllLayers];
        for (i, &tm) in layer_modes.iter().enumerate() {
            if rect::contains(lay.layer_r[i], pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.layer_mode = tm;
                }
                return true;
            }
        }

        if rect::contains(lay.opacity_slider_r, pt) {
            self.surf_win.drag = Some(SurfaceDrag::Opacity);
            self.apply_surface_slider(SurfaceDrag::Opacity, &lay, pt.0);
            return true;
        }
        if rect::contains(lay.gloss_slider_r, pt) {
            self.surf_win.drag = Some(SurfaceDrag::Gloss);
            self.apply_surface_slider(SurfaceDrag::Gloss, &lay, pt.0);
            return true;
        }
        if rect::contains(lay.outline_btn_r, pt) {
            if let Some(s) = self.fields.surfaces.get_mut(si) {
                s.appearance.outline = !s.appearance.outline;
            }
            return true;
        }
        if rect::contains(lay.outline_slider_r, pt) {
            if self.fields.surfaces.get(si).is_some_and(|s| s.appearance.outline) {
                self.surf_win.drag = Some(SurfaceDrag::OutlineWidth);
                self.apply_surface_slider(SurfaceDrag::OutlineWidth, &lay, pt.0);
                return true;
            }
        }
        if rect::contains(lay.mesh_ov_r, pt) {
            if let Some(s) = self.fields.surfaces.get_mut(si) {
                s.appearance.mesh_overlay = !s.appearance.mesh_overlay;
            }
            return true;
        }
        if rect::contains(lay.flat_r, pt) {
            if let Some(s) = self.fields.surfaces.get_mut(si) {
                s.appearance.flat_shading = !s.appearance.flat_shading;
            }
            return true;
        }

        for (i, &(_, pc, nc)) in LOBE_PALETTES.iter().take(6).enumerate() {
            if rect::contains(lay.palette_r[i], pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.pos_color = pc;
                    s.appearance.neg_color = nc;
                }
                return true;
            }
        }
        for (i, &col) in SWATCH_COLORS.iter().take(10).enumerate() {
            if rect::contains(lay.pos_swatch_r[i], pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.pos_color = col;
                }
                return true;
            }
            if rect::contains(lay.neg_swatch_r[i], pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.neg_color = col;
                }
                return true;
            }
        }

        // Mapping controls
        let can_wf_esp = self.fields.can_compute_wavefunction_esp();
        let surf_is_mapped = self.fields.surfaces.get(si).is_some_and(|s| s.is_mapped());
        if rect::contains(lay.map_field_r, pt)
            && (surf_is_mapped || self.fields.grids.len() >= 2 || can_wf_esp)
        {
            let cur_m = self.fields.surfaces.get(si).and_then(|s| s.mapped_field);
            let cur_esp = self.fields.surfaces.get(si).is_some_and(|s| s.mapped_computed_esp);
            let n = self.fields.grids.len();
            if cur_esp {
                self.fields.set_surface_mapping(si, None, self.mol.origin);
            } else {
                match cur_m {
                    None if n > 0 => self.fields.set_surface_mapping(si, Some(0), self.mol.origin),
                    Some(k) if k + 1 < n => self.fields.set_surface_mapping(si, Some(k + 1), self.mol.origin),
                    _ if can_wf_esp => {
                        self.fields.request_computed_esp(si, false, self.mol.origin);
                    }
                    _ => self.fields.set_surface_mapping(si, None, self.mol.origin),
                }
            }
            return true;
        }
        if rect::contains(lay.auto_esp_r, pt) {
            if let Some(pot_idx) = self.find_potential_field() {
                self.fields.set_surface_mapping(si, Some(pot_idx), self.mol.origin);
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.colormap = ColormapKind::RedWhiteBlue;
                    s.appearance.colormap_reverse = false;
                }
                return true;
            } else if can_wf_esp {
                // Shift+click computes ESP on full grid as well (for Cube export)
                let also_grid = self.input.mods.shift_key();
                self.fields.request_computed_esp(si, also_grid, self.mol.origin);
                return true;
            }
        }

        let is_mapped = self.fields.surfaces.get(si).is_some_and(|s| s.is_mapped());
        if is_mapped {
            for (i, &cm) in ColormapKind::ALL.iter().enumerate() {
                if rect::contains(lay.cmap_r[i], pt) {
                    if let Some(s) = self.fields.surfaces.get_mut(si) {
                        s.appearance.colormap = cm;
                    }
                    return true;
                }
            }
            if rect::contains(lay.cmap_rev_r, pt) {
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.colormap_reverse = !s.appearance.colormap_reverse;
                }
                return true;
            }
            if rect::contains(lay.map_min_r, pt) {
                let s = &self.fields.surfaces[si];
                let native_ev = s.mapped_field.and_then(|mi| self.fields.grids.get(mi)).is_some_and(|g| g.native_ev);
                let v = s.appearance.map_min * s.appearance.map_units.factor_from_native(native_ev);
                let mut inp = TextInput::new_selected(format!("{v:.4}"), true, 12);
                inp.mouse_down(pt.0, lay.map_min_r.0, scale, true);
                self.surf_win.active_input = Some((SurfaceTextField::MapMin, inp));
                return true;
            }
            if rect::contains(lay.map_max_r, pt) {
                let s = &self.fields.surfaces[si];
                let native_ev = s.mapped_field.and_then(|mi| self.fields.grids.get(mi)).is_some_and(|g| g.native_ev);
                let v = s.appearance.map_max * s.appearance.map_units.factor_from_native(native_ev);
                let mut inp = TextInput::new_selected(format!("{v:.4}"), true, 12);
                inp.mouse_down(pt.0, lay.map_max_r.0, scale, true);
                self.surf_win.active_input = Some((SurfaceTextField::MapMax, inp));
                return true;
            }
            if rect::contains(lay.map_auto_r, pt) {
                self.fields.auto_range_surface(si);
                return true;
            }
            for (i, &u) in DisplayUnits::ALL.iter().enumerate() {
                if rect::contains(lay.unit_r[i], pt) {
                    if let Some(s) = self.fields.surfaces.get_mut(si) {
                        s.appearance.map_units = u;
                    }
                    return true;
                }
            }
        }

        false
    }

    pub(crate) fn flush_pending_iso_rebuild(&mut self) {
        if let Some(si) = self.fields.pending_iso_rebuild.take() {
            self.fields.rebuild_surface(si, self.mol.origin);
        }
    }

    pub(crate) fn surface_mouse_up(&mut self) -> bool {
        let mut changed = false;
        if let Some((_, inp)) = &mut self.surf_win.active_input {
            inp.mouse_up();
        }
        if let Some(drag) = self.surf_win.drag.take() {
            if drag == SurfaceDrag::Iso {
                self.flush_pending_iso_rebuild();
            } else if drag == SurfaceDrag::ListScroll {
                VerticalScrollbar::mouse_up(&mut self.surf_win.scrollbar);
            }
            changed = true;
        }
        changed
    }

    pub(crate) fn handle_surface_input_key(&mut self, key: &Key) -> bool {
        let Some((kind, mut inp)) = self.surf_win.active_input.take() else {
            return false;
        };
        let is_signed = matches!(kind, SurfaceTextField::MapMin | SurfaceTextField::MapMax);
        match key.as_ref() {
            Key::Named(NamedKey::Escape) => return true,
            Key::Named(NamedKey::Enter) => {
                self.surf_win.active_input = Some((kind, inp));
                self.commit_surface_input();
                return true;
            }
            Key::Character(s) if !self.input.mods.control_key() && !self.input.mods.super_key() => {
                let mut filtered = String::new();
                for ch in s.chars() {
                    if ch.is_ascii_digit()
                        || ch == '.'
                        || ch == 'e'
                        || ch == 'E'
                        || (is_signed && ch == '-')
                        || ch == '-'
                    {
                        filtered.push(ch);
                    }
                }
                if !filtered.is_empty() {
                    inp.insert_str(&filtered);
                }
            }
            _ => {
                inp.handle_key(key, self.input.mods);
            }
        }
        self.surf_win.active_input = Some((kind, inp));
        true
    }

    fn commit_surface_input(&mut self) {
        let Some((kind, inp)) = self.surf_win.active_input.take() else {
            return;
        };
        let Some(si) = self.fields.selected_surface else {
            return;
        };
        let txt = inp.text.trim();
        match kind {
            SurfaceTextField::Iso => {
                if self.fields.iso_locked {
                    return;
                }
                if let Ok(v) = txt.parse::<f32>() {
                    if v.is_finite() && v > 1e-6 {
                        if let Some(s) = self.fields.surfaces.get_mut(si) {
                            s.iso = v;
                        }
                        self.fields.rebuild_surface(si, self.mol.origin);
                    }
                }
            }
            SurfaceTextField::MapMin => {
                if let Ok(v) = txt.parse::<f32>() {
                    if v.is_finite() {
                        let native_ev = self.fields.surfaces.get(si).and_then(|s| s.mapped_field).and_then(|mi| self.fields.grids.get(mi)).is_some_and(|g| g.native_ev);
                        if let Some(s) = self.fields.surfaces.get_mut(si) {
                            let fac = s.appearance.map_units.factor_from_native(native_ev);
                            s.appearance.map_min = v / fac;
                            s.appearance.map_auto = false;
                        }
                    }
                }
            }
            SurfaceTextField::MapMax => {
                if let Ok(v) = txt.parse::<f32>() {
                    if v.is_finite() {
                        let native_ev = self.fields.surfaces.get(si).and_then(|s| s.mapped_field).and_then(|mi| self.fields.grids.get(mi)).is_some_and(|g| g.native_ev);
                        if let Some(s) = self.fields.surfaces.get_mut(si) {
                            let fac = s.appearance.map_units.factor_from_native(native_ev);
                            s.appearance.map_max = v / fac;
                            s.appearance.map_auto = false;
                        }
                    }
                }
            }
        }
    }

    fn surface_input_rect(&self, kind: SurfaceTextField, lay: &SurfaceLayout) -> Rect {
        match kind {
            SurfaceTextField::Iso => lay.iso_input_r,
            SurfaceTextField::MapMin => lay.map_min_r,
            SurfaceTextField::MapMax => lay.map_max_r,
        }
    }

    fn apply_surface_slider(&mut self, drag: SurfaceDrag, lay: &SurfaceLayout, mx: f32) {
        let Some(si) = self.fields.selected_surface else {
            return;
        };
        let scale = self.surf_win.win.scale();
        let pad = px(6, scale) as f32;
        let slider_t = |r: Rect| {
            let x0 = r.0 as f32 + pad;
            let w = (r.2 as f32 - 2.0 * pad).max(1.0);
            ((mx - x0) / w).clamp(0.0, 1.0)
        };
        match drag {
            SurfaceDrag::Iso => {
                if self.fields.iso_locked {
                    return;
                }
                let t = slider_t(lay.iso_slider_r);
                let max_abs = self.fields.surfaces.get(si).and_then(|s| self.fields.grids.get(s.field_idx)).map_or(1.0, |g| g.max_abs());
                let new_iso = slider_to_iso(t, max_abs);
                if self.uses_gpu_iso_preview() {
                    self.fields.stage_iso_drag(si, new_iso);
                } else {
                    if let Some(s) = self.fields.surfaces.get_mut(si) {
                        s.iso = new_iso;
                    }
                    self.fields.rebuild_surface(si, self.mol.origin);
                }
            }
            SurfaceDrag::Opacity => {
                let t = slider_t(lay.opacity_slider_r);
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.opacity = (0.05 + t * 0.95).clamp(0.05, 1.0);
                }
            }
            SurfaceDrag::Gloss => {
                let t = slider_t(lay.gloss_slider_r);
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.specular = t.clamp(0.0, 1.0);
                }
            }
            SurfaceDrag::OutlineWidth => {
                let t = slider_t(lay.outline_slider_r);
                if let Some(s) = self.fields.surfaces.get_mut(si) {
                    s.appearance.outline_width = 0.8 + t * 2.7;
                }
            }
            SurfaceDrag::ListScroll => {}
        }
    }

    pub(crate) fn active_list_scrollbar(&self, lay: &SurfaceLayout, scale: f32) -> Option<ScrollbarGeometry> {
        let vis = self.surface_visible_list_rows();
        match self.surf_win.tab {
            SurfaceTab::Orbitals => {
                let total = self.fields.filtered_mo_indices(self.surf_win.spin_filter).len();
                VerticalScrollbar::layout_in_card(lay.fields_r, lay.mo_list_top, scale, total, vis, self.surf_win.mo_scroll)
            }
            SurfaceTab::Densities => {
                let total = self.fields.density_options().len();
                VerticalScrollbar::layout_in_card(lay.fields_r, lay.fields_list_top, scale, total, vis, self.surf_win.dens_scroll)
            }
            SurfaceTab::Fields => {
                let total = self.fields.grids.len();
                VerticalScrollbar::layout_in_card(lay.fields_r, lay.fields_list_top, scale, total, vis, self.surf_win.field_scroll)
            }
        }
    }

    fn apply_surface_list_scroll_drag(&mut self, lay: &SurfaceLayout, scale: f32, mouse_y: f32) {
        let Some(geom) = self.active_list_scrollbar(lay, scale) else {
            return;
        };
        let sb_state = self.surf_win.scrollbar;
        let scroll = match self.surf_win.tab {
            SurfaceTab::Orbitals => &mut self.surf_win.mo_scroll,
            SurfaceTab::Densities => &mut self.surf_win.dens_scroll,
            SurfaceTab::Fields => &mut self.surf_win.field_scroll,
        };
        let _ = VerticalScrollbar::mouse_move(geom, mouse_y, &sb_state, scroll);
    }

    pub(crate) fn remove_loaded_field(&mut self, idx: usize) -> bool {
        let Some(label) = self.fields.remove_field(idx) else {
            return false;
        };
        let vis = self.surface_visible_list_rows();
        let max_scroll = self.fields.grids.len().saturating_sub(vis);
        self.surf_win.field_scroll = self.surf_win.field_scroll.min(max_scroll);
        if self.surf_win.hover_field.is_some_and(|h| h >= self.fields.grids.len()) {
            self.surf_win.hover_field = None;
        }
        if let Some(sid) = self.color_win.surface_id {
            if !self.fields.surfaces.iter().any(|s| s.id == sid) {
                self.close_color_picker();
            }
        }
        self.message = format!("Removed field: {label}");
        true
    }

    pub(crate) fn field_row_del_rect(&self, lay: &SurfaceLayout, scale: f32, visible_row: usize) -> Rect {
        let sb = self.active_list_scrollbar(lay, scale);
        let row_w = if let Some(g) = sb {
            (g.track_r.0 - lay.fields_r.0 - px(9, scale)).max(px(60, scale))
        } else {
            lay.fields_r.2 - px(10, scale)
        };
        let ry = lay.fields_list_top + visible_row as i32 * lay.field_row_h;
        let rr = (lay.fields_r.0 + px(5, scale), ry, row_w, lay.field_row_h - px(3, scale));
        field_row_delete_rect(rr, scale)
    }

    pub(crate) fn active_iso_slider_pos(&self) -> f32 {
        self.fields.active_surface().map_or(0.5, |s| {
            let max_abs = if self.fields.iso_locked {
                self.fields
                    .iso_lock_max_abs
                    .or_else(|| self.fields.grids.get(s.field_idx).map(|g| g.max_abs()))
                    .unwrap_or(1.0)
            } else {
                self.fields.grids.get(s.field_idx).map_or(1.0, |g| g.max_abs())
            };
            iso_to_slider(s.iso, max_abs)
        })
    }

    fn step_active_iso(&mut self, factor: f32) {
        if self.fields.iso_locked {
            return;
        }
        let Some(si) = self.fields.selected_surface else {
            return;
        };
        if self.fields.is_auto_iso_pending(si) {
            return;
        }
        if let Some(s) = self.fields.surfaces.get_mut(si) {
            let max_abs = self.fields.grids.get(s.field_idx).map_or(10.0, |g| g.max_abs()).max(1e-3);
            s.iso = (s.iso * factor).clamp(1e-5, max_abs * 0.98);
        }
        self.fields.rebuild_surface(si, self.mol.origin);
    }
}

fn field_row_delete_rect(rr: Rect, scale: f32) -> Rect {
    let del_sz = px(20, scale);
    (
        rr.0 + rr.2 - del_sz - px(4, scale),
        rr.1 + (rr.3 - del_sz) / 2,
        del_sz,
        del_sz,
    )
}

fn draw_picker_chip(canvas: &mut Canvas, r: Rect, color: u32, enabled: bool, scale: f32) {
    let chip = px(12, scale).max(8);
    let cx = r.0 + px(7, scale);
    let cy = r.1 + (r.3 - chip) / 2;
    let fill = if enabled { color } else { 0xe2e8f0 };
    let border = if enabled { 0x475569 } else { 0xcbd5e1 };
    canvas.rounded_rect(cx, cy, chip, chip, 3.0 * scale, fill, border, 1.0);
}

fn draw_input_box(canvas: &mut Canvas, r: Rect, text: &str, enabled: bool, scale: f32) {
    let (bg, bd, fg) = if enabled {
        (0xffffff, 0x94a3b8, 0x0f172a)
    } else {
        (0xf8fafc, 0xe2e8f0, 0x94a3b8)
    };
    canvas.rounded_rect(r.0, r.1, r.2, r.3, 4.0 * scale, bg, bd, 1.0);
    canvas.text_ui(r.0 + px(6, scale), r.1 + r.3 / 2, text, fg, 11.0 * scale, false, 1.0);
}

fn truncate_ui(s: &str, max_w: i32, font_px: f32, bold: bool) -> String {
    if Canvas::measure_text_ui(s, font_px, bold) <= max_w {
        return s.to_string();
    }
    let mut out = String::new();
    for ch in s.chars() {
        out.push(ch);
        let cand = format!("{out}..");
        if Canvas::measure_text_ui(&cand, font_px, bold) > max_w {
            out.pop();
            break;
        }
    }
    format!("{out}..")
}

fn fmt_iso(v: f32) -> String {
    if v >= 0.1 {
        format!("{v:.3}")
    } else if v >= 0.001 {
        format!("{v:.4}")
    } else {
        format!("{v:.5}")
    }
}

fn iso_to_slider(iso: f32, max_abs: f32) -> f32 {
    let lo = 1e-4_f32.ln();
    let hi = (max_abs.max(0.05) * 0.95).ln();
    if (hi - lo).abs() < 1e-4 {
        return 0.5;
    }
    ((iso.max(1e-4).ln() - lo) / (hi - lo)).clamp(0.0, 1.0)
}

fn slider_to_iso(t: f32, max_abs: f32) -> f32 {
    let lo = 1e-4_f32.ln();
    let hi = (max_abs.max(0.05) * 0.95).ln();
    (lo + t.clamp(0.0, 1.0) * (hi - lo)).exp()
}
