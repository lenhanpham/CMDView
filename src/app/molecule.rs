//! Nhận diện liên kết (qua `PairGrid` O(N)), chỉnh liên kết và đo hình học (khoảng cách, góc, nhị diện).

use super::App;
use crate::chem::bonds::{self, Bond, Method};
use crate::chem::{cross, dot, len, sub};

impl App {
    pub(crate) fn rebuild_pairs(&mut self) {
        self.mol.pair_grid.find_pairs(&self.mol.atoms, &mut self.mol.pairs);
    }

    pub(crate) fn perceive(&mut self) {
        self.mol.bonds = bonds::perceive(&self.mol.atoms, &self.mol.pairs, &self.mol.file_bonds, self.mol.method);
        self.input.last_bond_click = None;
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
        }
        self.input.pick.clear();
        self.input.last_bond_click = None;
    }
}
