//! Molecular & calculation Properties subwindow (`Analyse -> Properties`, shortcut `P`)
//! displaying grouped summary metadata, atomic partial charges, and Cartesian forces.

use super::{App, PropsTab, SubWindow};
use crate::io::properties::{self, MolecularProperties};
use crate::render::Canvas;
use crate::ui::{
    PropsLayout, ScrollbarGeometry, VerticalScrollbar, px, rect,
    widgets::{ToolbarButton, TooltipSpec},
};
use std::time::Instant;
use winit::keyboard::{Key, NamedKey};

enum SummaryRow {
    Section(&'static str),
    Item(String, String),
}

fn build_summary_rows(data: &MolecularProperties) -> Vec<SummaryRow> {
    let mut rows = Vec::new();
    for (sec, items) in data.summary_sections() {
        rows.push(SummaryRow::Section(sec));
        for (k, v) in items {
            rows.push(SummaryRow::Item(k, v));
        }
    }
    rows
}

fn truncate_text_ui(text: &str, max_w: i32, font_px: f32, bold: bool) -> String {
    if max_w <= 0 || Canvas::measure_text_ui(text, font_px, bold) <= max_w {
        return text.to_string();
    }
    let ellipsis = "...";
    let ell_w = Canvas::measure_text_ui(ellipsis, font_px, bold);
    if ell_w >= max_w {
        return ellipsis.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        let mut cand = out.clone();
        cand.push(ch);
        if Canvas::measure_text_ui(&cand, font_px, bold) + ell_w > max_w {
            break;
        }
        out.push(ch);
    }
    out.push_str(ellipsis);
    out
}

impl App {
    pub(crate) fn properties_scale(&self) -> f32 {
        self.props_win.win.scale()
    }

    pub(crate) fn properties_window_title(&self) -> String {
        if let Some(prog) = self
            .props_win
            .data
            .as_ref()
            .and_then(|d| d.program.as_deref())
        {
            format!("CMDView — Molecular Properties ({prog})")
        } else {
            "CMDView — Molecular Properties".to_string()
        }
    }

    pub(crate) fn refresh_properties_data(&mut self) -> bool {
        let primary = self
            .mol
            .analysis_path
            .as_deref()
            .or(self.mol.source_path.as_deref());
        let attached = self.props_win.attached_wf_path.as_deref();
        let has_distinct_attached =
            attached.is_some_and(|ap| Some(ap) != primary) && self.fields.wavefunction.is_some();
        let primary_wf = if !has_distinct_attached {
            self.fields.wavefunction.as_deref()
        } else {
            None
        };
        let primary_props = primary.and_then(|p| properties::from_file_with_wf(p, primary_wf));
        let attached_props = attached
            .filter(|ap| Some(*ap) != primary)
            .and_then(|p| properties::from_file_with_wf(p, self.fields.wavefunction.as_deref()));
        let used_primary = primary_props.is_some();
        let mut props = primary_props.or(attached_props.clone()).unwrap_or_default();
        let replace_wf_metadata = used_primary && has_distinct_attached;
        let origin = self.mol.origin;
        let file_atoms: Vec<crate::chem::Atom> = self
            .mol
            .atoms
            .iter()
            .map(|a| crate::chem::Atom {
                s: a.s.clone(),
                p: [
                    a.p[0] + origin[0],
                    a.p[1] + origin[1],
                    a.p[2] + origin[2],
                ],
            })
            .collect();
        props.enrich_from_molecule_and_wavefunction_ex(
            &file_atoms,
            self.fields.wavefunction.as_deref(),
            self.props_win.wf_format_id.as_deref(),
            replace_wf_metadata,
        );
        if replace_wf_metadata
            && attached_props
                .as_ref()
                .is_some_and(|ap| ap.non_canonical_orbitals)
        {
            props.non_canonical_orbitals = true;
            props.homo_eh = None;
            props.lumo_eh = None;
            props.beta_homo_eh = None;
            props.beta_lumo_eh = None;
        }
        if has_distinct_attached {
            props.wavefunction_source = attached
                .and_then(|p| p.file_name())
                .and_then(|s| s.to_str())
                .map(str::to_string);
        }
        if !props.has_meaningful_data() {
            self.props_win.data = None;
            return false;
        }
        if props.charge_sets.is_empty() || self.props_win.charge_scheme >= props.charge_sets.len() {
            self.props_win.charge_scheme = 0;
        }
        if (self.props_win.tab == PropsTab::Charges && props.charge_sets.is_empty())
            || (self.props_win.tab == PropsTab::Forces && props.forces_eh_bohr.is_empty())
        {
            self.props_win.tab = PropsTab::Summary;
            self.props_win.scroll = 0;
        }
        if self
            .props_win
            .selected_atom
            .is_some_and(|i| i >= self.mol.atoms.len())
        {
            self.props_win.selected_atom = None;
        }
        self.props_win.data = Some(props);
        let max_scroll = self
            .props_total_rows()
            .saturating_sub(self.props_visible_rows());
        self.props_win.scroll = self.props_win.scroll.min(max_scroll);
        true
    }

    pub(crate) fn close_properties_window(&mut self) {
        self.props_win.want = false;
        self.props_win.scrollbar = crate::ui::ScrollbarState::default();
        self.props_win.hover_row = None;
    }

    pub(crate) fn toggle_properties_window(&mut self) {
        if self.props_win.want {
            self.close_properties_window();
            return;
        }
        if self.props_win.data.is_some() || self.refresh_properties_data() {
            self.props_win.want = true;
        } else {
            self.message = "No calculation metadata found in this file".into();
        }
    }

    pub(crate) fn props_layout(&self, w: i32, _h: i32, scale: f32) -> PropsLayout {
        let pad = px(10, scale);
        let gap = px(6, scale);
        let btn_y = px(36, scale);
        let btn_h = px(22, scale);
        let header_h = px(66, scale);

        let sum_w = px(78, scale);
        let chg_w = px(114, scale);
        let frc_w = px(68, scale);
        let sch_w = px(136, scale);
        let csv_w = px(56, scale);

        let summary_r = (pad, btn_y, sum_w, btn_h);
        let charges_r = (summary_r.0 + sum_w + gap, btn_y, chg_w, btn_h);
        let forces_r = (charges_r.0 + chg_w + gap, btn_y, frc_w, btn_h);
        let scheme_r = (forces_r.0 + frc_w + gap, btn_y, sch_w, btn_h);
        let csv_x = (w - pad - csv_w).max(scheme_r.0 + sch_w + gap);
        let csv_r = (csv_x, btn_y, csv_w, btn_h);

        PropsLayout {
            summary_r,
            charges_r,
            forces_r,
            scheme_r,
            csv_r,
            body_top: header_h + px(6, scale),
            table_hdr_y: header_h,
            table_top: header_h + px(22, scale),
            row_h: px(20, scale),
        }
    }

    pub(crate) fn props_enabled_mask(&self) -> [bool; 5] {
        let (has_charges, n_schemes, has_forces) = match &self.props_win.data {
            Some(d) => (
                !d.charge_sets.is_empty(),
                d.charge_sets.len(),
                !d.forces_eh_bohr.is_empty(),
            ),
            None => (false, 0, false),
        };
        [
            true,
            has_charges,
            has_forces,
            self.props_win.tab == PropsTab::Charges && n_schemes > 1,
            self.props_win.data.is_some(),
        ]
    }

    fn build_props_buttons(
        lay: &PropsLayout,
        tab: PropsTab,
        mask: [bool; 5],
        n_schemes: usize,
        scheme_name: Option<&str>,
    ) -> [ToolbarButton<'static>; 5] {
        let scheme_label: &'static str = match scheme_name {
            Some("Mulliken") => "Scheme: Mulliken",
            Some("APT") => "Scheme: APT",
            Some("Loewdin") => "Scheme: Loewdin",
            Some("Mayer") => "Scheme: Mayer",
            Some("Hirshfeld") => "Scheme: Hirshfeld",
            Some("CM5") => "Scheme: CM5",
            Some("NPA") => "Scheme: NPA",
            Some("NBO") => "Scheme: NBO",
            Some("ESP") => "Scheme: ESP",
            Some("CHELPG") => "Scheme: CHELPG",
            Some("MBIS") => "Scheme: MBIS",
            Some(_) => "Scheme: Custom",
            None => "Scheme: —",
        };
        [
            ToolbarButton {
                rect: lay.summary_r,
                label: "Summary",
                active: tab == PropsTab::Summary,
                enabled: mask[0],
                tooltip: TooltipSpec {
                    title: "Calculation summary",
                    shortcut: "1",
                    desc: "Show method, basis, energies, thermochemistry, dipole, and convergence.",
                },
            },
            ToolbarButton {
                rect: lay.charges_r,
                label: "Atomic Charges",
                active: tab == PropsTab::Charges,
                enabled: mask[1],
                tooltip: TooltipSpec {
                    title: if mask[1] {
                        "Atomic partial charges"
                    } else {
                        "Atomic Charges (unavailable)"
                    },
                    shortcut: if mask[1] { "2" } else { "" },
                    desc: if mask[1] {
                        "Inspect per-atom partial charges and click a row to highlight the atom."
                    } else {
                        "No atomic partial charge population tables were found in this file."
                    },
                },
            },
            ToolbarButton {
                rect: lay.forces_r,
                label: "Forces",
                active: tab == PropsTab::Forces,
                enabled: mask[2],
                tooltip: TooltipSpec {
                    title: if mask[2] {
                        "Cartesian atomic forces"
                    } else {
                        "Forces (unavailable)"
                    },
                    shortcut: if mask[2] { "3" } else { "" },
                    desc: if mask[2] {
                        "Inspect Cartesian forces (Eh/Bohr) on each atom at the final step."
                    } else {
                        "No Cartesian atomic force table was found in this file."
                    },
                },
            },
            ToolbarButton {
                rect: lay.scheme_r,
                label: scheme_label,
                active: false,
                enabled: mask[3],
                tooltip: TooltipSpec {
                    title: if mask[3] {
                        "Cycle charge scheme"
                    } else {
                        "Charge scheme"
                    },
                    shortcut: if mask[3] { "C" } else { "" },
                    desc: if mask[3] {
                        "Switch between available population analysis schemes (Mulliken, Loewdin, APT, NPA, Mayer, ESP)."
                    } else if tab != PropsTab::Charges {
                        "Switch to the Atomic Charges tab to cycle population schemes."
                    } else if n_schemes == 1 {
                        "Only one atomic charge scheme is present in this file."
                    } else {
                        "No atomic charge schemes available."
                    },
                },
            },
            ToolbarButton {
                rect: lay.csv_r,
                label: "CSV",
                active: false,
                enabled: mask[4],
                tooltip: TooltipSpec {
                    title: "Export active tab to CSV",
                    shortcut: "S",
                    desc: "Save the currently displayed Summary, Charges, or Forces table as a CSV file.",
                },
            },
        ]
    }

    pub(crate) fn props_toolbar_buttons(&self, lay: &PropsLayout) -> [ToolbarButton<'static>; 5] {
        let mask = self.props_enabled_mask();
        let n_schemes = self
            .props_win
            .data
            .as_ref()
            .map_or(0, |d| d.charge_sets.len());
        let scheme_name = self
            .props_win
            .data
            .as_ref()
            .and_then(|d| d.charge_sets.get(self.props_win.charge_scheme))
            .map(|cs| cs.name.as_str());
        Self::build_props_buttons(lay, self.props_win.tab, mask, n_schemes, scheme_name)
    }

    pub(crate) fn trigger_props_button(&mut self, idx: usize) -> bool {
        let mask = self.props_enabled_mask();
        if idx >= mask.len() || !mask[idx] {
            return false;
        }
        match idx {
            0 => {
                if self.props_win.tab != PropsTab::Summary {
                    self.props_win.tab = PropsTab::Summary;
                    self.props_win.scroll = 0;
                    self.props_win.hover_row = None;
                }
                true
            }
            1 => {
                if self.props_win.tab != PropsTab::Charges {
                    self.props_win.tab = PropsTab::Charges;
                    self.props_win.scroll = 0;
                    self.props_win.hover_row = None;
                }
                true
            }
            2 => {
                if self.props_win.tab != PropsTab::Forces {
                    self.props_win.tab = PropsTab::Forces;
                    self.props_win.scroll = 0;
                    self.props_win.hover_row = None;
                }
                true
            }
            3 => {
                if let Some(d) = &self.props_win.data
                    && d.charge_sets.len() > 1
                {
                    self.props_win.charge_scheme =
                        (self.props_win.charge_scheme + 1) % d.charge_sets.len();
                    return true;
                }
                false
            }
            4 => {
                self.export_properties_csv();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn props_total_rows(&self) -> usize {
        let Some(d) = &self.props_win.data else {
            return 0;
        };
        match self.props_win.tab {
            PropsTab::Summary => d
                .summary_sections()
                .iter()
                .map(|(_, items)| 1 + items.len())
                .sum(),
            PropsTab::Charges => d
                .charge_sets
                .get(self.props_win.charge_scheme)
                .map_or(0, |cs| cs.charges.len()),
            PropsTab::Forces => d.forces_eh_bohr.len(),
        }
    }

    pub(crate) fn props_visible_rows(&self) -> usize {
        let (w, h) = self.props_win.win.size;
        let scale = self.properties_scale();
        let lay = self.props_layout(w, h, scale);
        let top = match self.props_win.tab {
            PropsTab::Summary => lay.body_top,
            PropsTab::Charges | PropsTab::Forces => lay.table_top,
        };
        ((h - top).max(0) / lay.row_h.max(1)) as usize
    }

    pub(crate) fn props_scrollbar(&self, w: i32, h: i32, scale: f32) -> Option<ScrollbarGeometry> {
        let total = self.props_total_rows();
        let lay = self.props_layout(w, h, scale);
        let top = match self.props_win.tab {
            PropsTab::Summary => lay.body_top,
            PropsTab::Charges | PropsTab::Forces => lay.table_top,
        };
        let visible = ((h - top).max(0) / lay.row_h.max(1)) as usize;
        VerticalScrollbar::layout_edge(w, h, top, scale, total, visible, self.props_win.scroll)
    }

    fn select_props_atom(&mut self, idx: usize, total: usize) -> bool {
        if idx >= total {
            return false;
        }
        self.props_win.selected_atom = Some(idx);
        if idx < self.mol.atoms.len() {
            self.input.pick = vec![idx];
            self.view.overlay_dirty = true;
            self.bump_style_rev();
        }
        let visible = self.props_visible_rows();
        if visible > 0 {
            if idx < self.props_win.scroll {
                self.props_win.scroll = idx;
            } else if idx >= self.props_win.scroll + visible {
                self.props_win.scroll = idx + 1 - visible;
            }
        }
        true
    }

    pub(crate) fn props_mouse_down(&mut self) -> bool {
        let (w, h) = self.props_win.win.size;
        let scale = self.properties_scale();
        let lay = self.props_layout(w, h, scale);
        let mouse = self.props_win.win.mouse;

        if let Some(sb) = self.props_scrollbar(w, h, scale)
            && VerticalScrollbar::mouse_down(
                sb,
                mouse,
                &mut self.props_win.scrollbar,
                &mut self.props_win.scroll,
            )
        {
            return true;
        }

        let btn_rects = [
            lay.summary_r,
            lay.charges_r,
            lay.forces_r,
            lay.scheme_r,
            lay.csv_r,
        ];
        if let Some(idx) = btn_rects.iter().position(|&r| rect::contains(r, mouse)) {
            let mask = self.props_enabled_mask();
            if mask[idx] {
                self.props_win.win.btn_focus = None;
                return self.trigger_props_button(idx);
            }
            return false;
        }

        if matches!(self.props_win.tab, PropsTab::Charges | PropsTab::Forces)
            && mouse.1 >= lay.table_top as f32
        {
            let total = self.props_total_rows();
            let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
            let max_scroll = total.saturating_sub(visible);
            let scroll = self.props_win.scroll.min(max_scroll);
            let slot = ((mouse.1 as i32 - lay.table_top) / lay.row_h.max(1)) as usize;
            let idx = scroll + slot;
            if slot < visible && idx < total {
                self.props_win.scroll = scroll;
                return self.select_props_atom(idx, total);
            }
        }
        false
    }

    pub(crate) fn props_mouse_move(&mut self) -> bool {
        self.props_mouse_move_at(Instant::now())
    }

    pub(crate) fn props_mouse_move_at(&mut self, now: Instant) -> bool {
        let (w, h) = self.props_win.win.size;
        let scale = self.properties_scale();
        let lay = self.props_layout(w, h, scale);
        let mouse = self.props_win.win.mouse;

        if self.props_win.scrollbar.dragging
            && let Some(sb) = self.props_scrollbar(w, h, scale)
        {
            return VerticalScrollbar::mouse_move(
                sb,
                mouse.1,
                &self.props_win.scrollbar,
                &mut self.props_win.scroll,
            );
        }

        let btns = self.props_toolbar_buttons(&lay);
        let mut changed = self.props_win.win.update_toolbar_hover_at(&btns, now);
        let over_sb = self
            .props_scrollbar(w, h, scale)
            .is_some_and(|sb| rect::contains(sb.track_r, mouse));

        let hover = if !over_sb
            && matches!(self.props_win.tab, PropsTab::Charges | PropsTab::Forces)
            && mouse.1 >= lay.table_top as f32
        {
            let total = self.props_total_rows();
            let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
            let scroll = self.props_win.scroll.min(total.saturating_sub(visible));
            let slot = ((mouse.1 as i32 - lay.table_top) / lay.row_h.max(1)) as usize;
            let idx = scroll + slot;
            (slot < visible && idx < total).then_some(idx)
        } else {
            None
        };
        if hover != self.props_win.hover_row {
            self.props_win.hover_row = hover;
            changed = true;
        }
        changed || over_sb
    }

    pub(crate) fn props_mouse_up(&mut self) -> bool {
        VerticalScrollbar::mouse_up(&mut self.props_win.scrollbar)
    }

    pub(crate) fn handle_props_key_action(&mut self, key: &Key) -> bool {
        match key.as_ref() {
            Key::Character("1") => self.trigger_props_button(0),
            Key::Character("2") => self.trigger_props_button(1),
            Key::Character("3") => self.trigger_props_button(2),
            Key::Character("c" | "C") => self.trigger_props_button(3),
            Key::Character("s" | "S" | "\u{0013}") => self.trigger_props_button(4),
            Key::Named(NamedKey::ArrowUp) => {
                let total = self.props_total_rows();
                let visible = self.props_visible_rows();
                if self.props_win.tab == PropsTab::Summary {
                    VerticalScrollbar::apply_wheel(&mut self.props_win.scroll, -1, total, visible)
                } else if total > 0 {
                    let next = self
                        .props_win
                        .selected_atom
                        .map_or(0, |cur| cur.saturating_sub(1));
                    self.select_props_atom(next, total)
                } else {
                    false
                }
            }
            Key::Named(NamedKey::ArrowDown) => {
                let total = self.props_total_rows();
                let visible = self.props_visible_rows();
                if self.props_win.tab == PropsTab::Summary {
                    VerticalScrollbar::apply_wheel(&mut self.props_win.scroll, 1, total, visible)
                } else if total > 0 {
                    let next = self
                        .props_win
                        .selected_atom
                        .map_or(0, |cur| (cur + 1).min(total - 1));
                    self.select_props_atom(next, total)
                } else {
                    false
                }
            }
            Key::Named(NamedKey::Tab) => {
                let delta = if self.input.mods.shift_key() { -1 } else { 1 };
                let mask = self.props_enabled_mask();
                self.props_win.win.step_toolbar_focus_enabled(&mask, delta)
            }
            Key::Named(NamedKey::Enter) => {
                let Some(idx) = self.props_win.win.btn_focus else {
                    return false;
                };
                self.trigger_props_button(idx)
            }
            Key::Named(NamedKey::Escape) => {
                let had_focus = self.props_win.win.btn_focus.take().is_some();
                let had_tip = self.props_win.win.tooltip.active_row().is_some();
                self.props_win.win.tooltip.clear();
                if !had_focus && !had_tip {
                    self.close_properties_window();
                }
                true
            }
            Key::Character("p" | "P") => {
                self.close_properties_window();
                true
            }
            _ => false,
        }
    }

    pub(crate) fn paint_properties(&self, canvas: &mut Canvas, scale: f32) {
        let (w, h) = (canvas.w, canvas.h);
        let lay = self.props_layout(w, h, scale);
        let pad = px(10, scale);

        // Top header bar
        let header_h = px(66, scale);
        canvas.rect(0, 0, w, header_h, 0xf8fafc, 0xe2e8f0, 1.0);

        let primary_fname = self
            .mol
            .analysis_path
            .as_deref()
            .or(self.mol.source_path.as_deref())
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());
        let attached_fname = self
            .props_win
            .attached_wf_path
            .as_deref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str());
        let fname_buf = match (primary_fname, attached_fname) {
            (Some(pf), Some(af)) if pf != af => format!("{pf} + {af}"),
            (Some(pf), _) => pf.to_string(),
            (None, Some(af)) => af.to_string(),
            (None, None) => "Current Molecule".to_string(),
        };
        let fname = fname_buf.as_str();
        let subtitle = match self.props_win.data.as_ref() {
            Some(d) => match (&d.program, &d.formula) {
                (Some(p), Some(f)) => format!("{fname}  •  {p}  •  {f}"),
                (Some(p), None) => format!("{fname}  •  {p}"),
                (None, Some(f)) => format!("{fname}  •  {f}"),
                (None, None) => fname.to_string(),
            },
            None => fname.to_string(),
        };
        let sub_clipped = truncate_text_ui(&subtitle, w - 2 * pad, 12.5 * scale, true);
        canvas.text_ui(
            pad,
            px(18, scale),
            &sub_clipped,
            0x0f172a,
            12.5 * scale,
            true,
            1.0,
        );

        let btns = self.props_toolbar_buttons(&lay);
        self.props_win.win.paint_toolbar(canvas, &btns, scale);

        let Some(data) = &self.props_win.data else {
            canvas.text_ui(
                pad,
                lay.body_top + px(20, scale),
                "No calculation metadata loaded.",
                0x64748b,
                12.0 * scale,
                false,
                1.0,
            );
            self.props_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
            return;
        };

        let sb = self.props_scrollbar(w, h, scale);
        let right_inset = sb.map_or(pad, |g| w - g.track_r.0 + px(6, scale));

        match self.props_win.tab {
            PropsTab::Summary => {
                let rows = build_summary_rows(data);
                let visible = ((h - lay.body_top).max(0) / lay.row_h.max(1)) as usize;
                let max_scroll = rows.len().saturating_sub(visible);
                let scroll = self.props_win.scroll.min(max_scroll);
                let row_w = (w - pad - right_inset).max(px(80, scale));
                let val_x = pad + px(188, scale);
                let val_max_w = (pad + row_w - val_x - px(6, scale)).max(px(40, scale));

                for slot in 0..visible {
                    let idx = scroll + slot;
                    let Some(row) = rows.get(idx) else {
                        break;
                    };
                    let ry = lay.body_top + slot as i32 * lay.row_h;
                    let cy = ry + lay.row_h / 2;
                    match row {
                        SummaryRow::Section(title) => {
                            canvas.rounded_rect(
                                pad,
                                ry + px(1, scale),
                                row_w,
                                (lay.row_h - px(2, scale)).max(2),
                                3.0 * scale,
                                0xf1f5f9,
                                0xe2e8f0,
                                1.0,
                            );
                            canvas.text_ui(
                                pad + px(8, scale),
                                cy,
                                title,
                                0x0f172a,
                                12.0 * scale,
                                true,
                                1.0,
                            );
                        }
                        SummaryRow::Item(k, v) => {
                            if idx % 2 == 1 {
                                canvas.rect(pad, ry, row_w, lay.row_h, 0xf8fafc, 0xf8fafc, 1.0);
                            }
                            let k_txt =
                                truncate_text_ui(k, px(172, scale), 12.0 * scale, false);
                            let v_txt = truncate_text_ui(v, val_max_w, 12.0 * scale, false);
                            canvas.text_ui(
                                pad + px(10, scale),
                                cy,
                                &k_txt,
                                0x475569,
                                12.0 * scale,
                                false,
                                1.0,
                            );
                            canvas.text_ui(
                                val_x,
                                cy,
                                &v_txt,
                                0x0f172a,
                                12.0 * scale,
                                false,
                                1.0,
                            );
                        }
                    }
                }
            }
            PropsTab::Charges => {
                let Some(cs) = data.charge_sets.get(self.props_win.charge_scheme) else {
                    self.props_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
                    return;
                };
                let hdr_h = px(22, scale);
                canvas.rect(0, lay.table_hdr_y, w, hdr_h, 0xe2e8f0, 0xcbd5e1, 1.0);
                let hcy = lay.table_hdr_y + hdr_h / 2;
                let has_aux = cs.aux_label.is_some() && !cs.aux_values.is_empty();
                let chg_hdr = format!("{} (e)", cs.name);
                canvas.text_ui(px(12, scale), hcy, "#", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(px(52, scale), hcy, "Atom", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(px(108, scale), hcy, "X (Å)", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(px(196, scale), hcy, "Y (Å)", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(px(284, scale), hcy, "Z (Å)", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(
                    px(376, scale),
                    hcy,
                    &chg_hdr,
                    0x1e293b,
                    11.5 * scale,
                    true,
                    1.0,
                );
                if has_aux
                    && let Some(aux_lbl) = cs.aux_label
                {
                    canvas.text_ui(
                        px(508, scale),
                        hcy,
                        aux_lbl,
                        0x1e293b,
                        11.5 * scale,
                        true,
                        1.0,
                    );
                }

                let total = cs.charges.len();
                let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
                let scroll = self.props_win.scroll.min(total.saturating_sub(visible));
                for slot in 0..visible {
                    let idx = scroll + slot;
                    let Some(&q) = cs.charges.get(idx) else {
                        break;
                    };
                    let ry = lay.table_top + slot as i32 * lay.row_h;
                    let cy = ry + lay.row_h / 2;
                    let selected = self.props_win.selected_atom == Some(idx);
                    let hovered = self.props_win.hover_row == Some(idx);
                    let bg = if selected {
                        0xdbeafe
                    } else if hovered {
                        0xe0f2fe
                    } else if idx % 2 == 0 {
                        0xffffff
                    } else {
                        0xf8fafc
                    };
                    canvas.rect(0, ry, w, lay.row_h, bg, bg, 1.0);

                    let sym = data
                        .atom_symbols
                        .get(idx)
                        .map(String::as_str)
                        .or_else(|| self.mol.atoms.get(idx).map(|a| a.s.as_str()))
                        .unwrap_or("?");
                    let pos = data
                        .atom_coords_ang
                        .get(idx)
                        .copied()
                        .or_else(|| {
                            self.mol.atoms.get(idx).map(|a| {
                                [
                                    a.p[0] + self.mol.origin[0],
                                    a.p[1] + self.mol.origin[1],
                                    a.p[2] + self.mol.origin[2],
                                ]
                            })
                        })
                        .unwrap_or([0.0, 0.0, 0.0]);
                    let q_col = if q > 1e-4 {
                        0xb91c1c
                    } else if q < -1e-4 {
                        0x1d4ed8
                    } else {
                        0x0f172a
                    };
                    canvas.text_ui(
                        px(12, scale),
                        cy,
                        &format!("{}", idx + 1),
                        0x475569,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(52, scale),
                        cy,
                        sym,
                        0x0f172a,
                        12.0 * scale,
                        true,
                        1.0,
                    );
                    canvas.text_ui(
                        px(108, scale),
                        cy,
                        &format!("{:+.4}", pos[0]),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(196, scale),
                        cy,
                        &format!("{:+.4}", pos[1]),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(284, scale),
                        cy,
                        &format!("{:+.4}", pos[2]),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(376, scale),
                        cy,
                        &format!("{q:+.5}"),
                        q_col,
                        12.0 * scale,
                        selected,
                        1.0,
                    );
                    if has_aux
                        && let Some(&aux) = cs.aux_values.get(idx)
                    {
                        canvas.text_ui(
                            px(508, scale),
                            cy,
                            &format!("{aux:+.5}"),
                            0x334155,
                            12.0 * scale,
                            false,
                            1.0,
                        );
                    }
                }
            }
            PropsTab::Forces => {
                let hdr_h = px(22, scale);
                canvas.rect(0, lay.table_hdr_y, w, hdr_h, 0xe2e8f0, 0xcbd5e1, 1.0);
                let hcy = lay.table_hdr_y + hdr_h / 2;
                canvas.text_ui(px(12, scale), hcy, "#", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(px(54, scale), hcy, "Atom", 0x1e293b, 11.5 * scale, true, 1.0);
                canvas.text_ui(
                    px(116, scale),
                    hcy,
                    "Fx (Eh/Bohr)",
                    0x1e293b,
                    11.5 * scale,
                    true,
                    1.0,
                );
                canvas.text_ui(
                    px(244, scale),
                    hcy,
                    "Fy (Eh/Bohr)",
                    0x1e293b,
                    11.5 * scale,
                    true,
                    1.0,
                );
                canvas.text_ui(
                    px(372, scale),
                    hcy,
                    "Fz (Eh/Bohr)",
                    0x1e293b,
                    11.5 * scale,
                    true,
                    1.0,
                );
                canvas.text_ui(
                    px(500, scale),
                    hcy,
                    "|F| (Eh/Bohr)",
                    0x1e293b,
                    11.5 * scale,
                    true,
                    1.0,
                );

                let total = data.forces_eh_bohr.len();
                let visible = ((h - lay.table_top).max(0) / lay.row_h.max(1)) as usize;
                let scroll = self.props_win.scroll.min(total.saturating_sub(visible));
                for slot in 0..visible {
                    let idx = scroll + slot;
                    let Some(&[fx, fy, fz]) = data.forces_eh_bohr.get(idx) else {
                        break;
                    };
                    let ry = lay.table_top + slot as i32 * lay.row_h;
                    let cy = ry + lay.row_h / 2;
                    let selected = self.props_win.selected_atom == Some(idx);
                    let hovered = self.props_win.hover_row == Some(idx);
                    let bg = if selected {
                        0xdbeafe
                    } else if hovered {
                        0xe0f2fe
                    } else if idx % 2 == 0 {
                        0xffffff
                    } else {
                        0xf8fafc
                    };
                    canvas.rect(0, ry, w, lay.row_h, bg, bg, 1.0);
                    let sym = data
                        .atom_symbols
                        .get(idx)
                        .map(String::as_str)
                        .or_else(|| self.mol.atoms.get(idx).map(|a| a.s.as_str()))
                        .unwrap_or("?");
                    let norm = (fx * fx + fy * fy + fz * fz).sqrt();
                    canvas.text_ui(
                        px(12, scale),
                        cy,
                        &format!("{}", idx + 1),
                        0x475569,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(54, scale),
                        cy,
                        sym,
                        0x0f172a,
                        12.0 * scale,
                        true,
                        1.0,
                    );
                    canvas.text_ui(
                        px(116, scale),
                        cy,
                        &format!("{fx:+.6}"),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(244, scale),
                        cy,
                        &format!("{fy:+.6}"),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(372, scale),
                        cy,
                        &format!("{fz:+.6}"),
                        0x334155,
                        12.0 * scale,
                        false,
                        1.0,
                    );
                    canvas.text_ui(
                        px(500, scale),
                        cy,
                        &format!("{norm:.6}"),
                        0x0f172a,
                        12.0 * scale,
                        selected,
                        1.0,
                    );
                }
            }
        }

        if let Some(geom) = sb {
            VerticalScrollbar::paint(
                canvas,
                geom,
                self.props_win.win.mouse,
                self.props_win.scrollbar.dragging,
                scale,
            );
        }

        self.props_win.win.paint_toolbar_tooltip(canvas, &btns, scale);
    }

    pub(crate) fn draw_properties(&mut self) {
        let Some(mut surf) = self.props_win.win.surface.take() else {
            return;
        };
        if let Some(sz) =
            SubWindow::render_into(self.props_win.win.window.as_ref(), &mut surf, |c, s| {
                self.paint_properties(c, s);
            })
        {
            self.props_win.win.size = sz;
        }
        self.props_win.win.surface = Some(surf);
    }
}
