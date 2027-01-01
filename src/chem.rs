//! Mô hình hóa học cốt lõi: nguyên tử, bảng nguyên tố, nhận diện liên kết và toán vector 3D.

pub(crate) mod basis;
pub(crate) mod bonds;
pub(crate) mod boys;
pub(crate) mod elements;
pub(crate) mod esp;
pub(crate) mod esp_local;
pub(crate) mod esp_multipole;
pub(crate) mod esp_tree;
pub(crate) mod grid;
pub(crate) mod math;
pub(crate) mod neighbors;
pub(crate) mod orbital_eval;
pub(crate) mod probes;
pub(crate) mod rys;
pub(crate) mod screening;

pub(crate) use basis::Wavefunction;
pub(crate) use grid::ScalarGrid;
pub(crate) use math::{cross, dot, len, sub};
pub(crate) use neighbors::PairGrid;

#[derive(Clone, Debug)]
pub(crate) struct Atom {
    pub(crate) s: String,
    pub(crate) p: [f32; 3],
}

/// (màu, bán kính cộng hóa trị, bán kính van der Waals)
#[inline]
pub(crate) fn element(s: &str) -> (u32, f32, f32) {
    let idx = match s {
        "H" => 0,
        "B" => 4,
        "C" => 5,
        "N" => 6,
        "O" => 7,
        "F" => 8,
        "Na" => 10,
        "Mg" => 11,
        "Al" => 12,
        "Si" => 13,
        "P" => 14,
        "S" => 15,
        "Cl" => 16,
        "K" => 18,
        "Ca" => 19,
        "Fe" => 25,
        "Cu" => 28,
        "Zn" => 29,
        "Br" => 34,
        "I" => 52,
        "Pb" => 81,
        _ => {
            return elements::TABLE
                .iter()
                .find(|e| e.0 == s)
                .map_or(elements::UNKNOWN, |e| (e.1, e.2, e.3));
        }
    };
    let e = elements::TABLE[idx];
    (e.1, e.2, e.3)
}

pub(crate) fn is_metal(s: &str) -> bool {
    ![
        "H", "He", "B", "C", "N", "O", "F", "Ne", "Si", "P", "S", "Cl", "Ar", "Ge", "As", "Se",
        "Br", "Kr", "Sb", "Te", "I", "Xe", "At", "Rn",
    ]
    .contains(&s)
}

/// Chấp nhận "CL", "cr1" hoặc số hiệu nguyên tử "24"; D (deuteri) coi như H
pub(crate) fn symbol(raw: &str) -> String {
    if let Ok(z) = raw.parse::<usize>() {
        if let Some(e) = elements::TABLE.get(z.wrapping_sub(1)) {
            return e.0.to_string();
        }
    }
    let name: String = raw
        .chars()
        .take_while(|c| c.is_alphabetic())
        .enumerate()
        .map(|(i, c)| {
            if i == 0 {
                c.to_ascii_uppercase()
            } else {
                c.to_ascii_lowercase()
            }
        })
        .collect();
    if name == "D" { "H".into() } else { name }
}
