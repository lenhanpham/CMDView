//! Nhận diện liên kết (qua `PairGrid` O(N)), chỉnh liên kết và đo hình học (khoảng cách, góc, nhị diện).

use super::App;
use crate::chem::bonds::{self, Bond, Method};
use crate::chem::{cross, dot, len, sub};

impl App {
    pub(crate) fn bump_geometry_rev(&mut self) {
        self.scene_cache.revs.geometry = self.scene_cache.revs.geometry.wrapping_add(1).max(1);
    }

    pub(crate) fn bump_topology_rev(&mut self) {
        self.scene_cache.revs.topology = self.scene_cache.revs.topology.wrapping_add(1).max(1);
    }

    pub(crate) fn bump_style_rev(&mut self) {
        self.scene_cache.revs.style = self.scene_cache.revs.style.wrapping_add(1).max(1);
    }

    #[allow(dead_code)]
    pub(crate) fn bump_label_rev(&mut self) {
        self.scene_cache.revs.labels = self.scene_cache.revs.labels.wrapping_add(1).max(1);
    }

    pub(crate) fn sync_atom_cache(&mut self) {
        if !self.mol.elem_cache_dirty && self.mol.elem_cache.len() == self.mol.atoms.len() {
            return;
        }
        self.mol.elem_cache.clear();
        self.mol.elem_cache.reserve(self.mol.atoms.len());
        for a in &self.mol.atoms {
            let (color, cov, vdw) = crate::chem::element(&a.s);
            let lum = 0.299 * (color >> 16 & 255) as f32
                + 0.587 * (color >> 8 & 255) as f32
                + 0.114 * (color & 255) as f32;
            let text_color = if lum < 110.0 { 0xffffff } else { 0x101418 };
            self.mol.elem_cache.push(super::AtomElemCache {
                color,
                cov,
                vdw,
                is_h: a.s == "H",
                text_color,
            });
        }
        self.mol.elem_cache_dirty = false;
        self.mol.label_cache.clear();
    }

    pub(crate) fn sync_label_cache(&mut self) {
        let mode = (self.view.symbols, self.view.numbers);
        if self.mol.label_cache.len() == self.mol.atoms.len() && self.mol.label_cache_mode == mode {
            return;
        }
        self.mol.label_cache.clear();
        self.mol.label_cache.reserve(self.mol.atoms.len());
        for (i, a) in self.mol.atoms.iter().enumerate() {
            if a.s == "H" {
                self.mol.label_cache.push(String::new());
            } else {
                let mut s = String::new();
                if mode.0 {
                    s.push_str(&a.s);
                }
                if mode.1 {
                    use std::fmt::Write;
                    let _ = write!(s, "{}", i + 1);
                }
                self.mol.label_cache.push(s);
            }
        }
        self.mol.label_cache_mode = mode;
        self.scene_cache.revs.labels = self.scene_cache.revs.labels.wrapping_add(1);
    }

    pub(crate) fn rebuild_pairs(&mut self) {
        self.mol.pair_grid.find_pairs(&self.mol.atoms, &mut self.mol.pairs);
    }

    pub(crate) fn perceive(&mut self) {
        self.mol.bonds = bonds::perceive(&self.mol.atoms, &self.mol.pairs, &self.mol.file_bonds, self.mol.method);
        self.input.last_bond_click = None;
        self.bump_topology_rev();
    }

    pub(crate) fn measure(&self) -> String {
        let name = |i: usize| format!("{}{}", self.mol.atoms[i].s, i + 1);
        let p = |i: usize| self.mol.atoms[i].p;
        match self.input.pick[..] {
            [a] => format!("Selected {}", name(a)),
            [a, b] => format!("{}–{}: {:.3} Å", name(a), name(b), len(sub(p(a), p(b)))),
            [a, b, c] => {
                let (u, v) = (sub(p(a), p(b)), sub(p(c), p(b)));
                let angle = (dot(u, v) / len(u) / len(v)).clamp(-1.0, 1.0).acos().to_degrees();
                format!("Angle {}–{}–{}: {:.2}°", name(a), name(b), name(c), angle)
            }
            [a, b, c, d] => {
                let (b1, b2, b3) = (sub(p(b), p(a)), sub(p(c), p(b)), sub(p(d), p(c)));
                let (n1, n2) = (cross(b1, b2), cross(b2, b3));
                let l2 = len(b2).max(1e-6);
                let y = dot(cross(n1, n2), [b2[0] / l2, b2[1] / l2, b2[2] / l2]);
                let dihedral = y.atan2(dot(n1, n2)).to_degrees();
                format!("Dihedral {}–{}–{}–{}: {:.2}°", name(a), name(b), name(c), name(d), dihedral)
            }
            _ => String::new(),
        }
    }

    pub(crate) fn cycle_method(&mut self) {
        self.mol.method = match self.mol.method {
            Method::Valence => Method::Length,
            Method::Length => Method::Single,
            Method::Single if !self.mol.file_bonds.is_empty() => Method::File,
            Method::Single | Method::File => Method::Valence,
        };
        self.perceive();
    }

    pub(crate) fn add_bond(&mut self) {
        let [a, b] = self.input.pick[..] else { return };
        if a == b {
            return;
        }
        let exists = self
            .mol
            .bonds
            .iter()
            .any(|x| (x.a == a && x.b == b) || (x.a == b && x.b == a));
        if !exists {
            self.mol.bonds.push(Bond {
                a,
                b,
                order: 1,
                aromatic: false,
                dative: false,
                side: [0.0; 3],
            });
            self.bump_topology_rev();
        }
        self.input.pick.clear();
        self.input.last_bond_click = None;
    }
}
