//! Tìm cặp nguyên tử có khả năng liên kết trong O(N) bằng lưới băm không gian tái sử dụng bộ nhớ.

use super::{element, is_metal, len, sub, Atom};

#[derive(Default)]
pub(crate) struct PairGrid {
    head: Vec<u32>,
    next: Vec<u32>,
    cell: Vec<[i32; 3]>,
}

impl PairGrid {
    pub(crate) fn find_pairs(&mut self, atoms: &[Atom], pairs: &mut Vec<(usize, usize)>) {
        pairs.clear();
        let n = atoms.len();
        if n <= 1 {
            return;
        }
        let check_pair = |a: &Atom, b: &Atom| -> bool {
            if a.s == "H" && b.s == "H" {
                return false;
            }
            let h = a.s == "H" || b.s == "H";
            let metal = is_metal(&a.s) || is_metal(&b.s);
            // Ngưỡng = tổng bán kính cộng hóa trị + dung sai (M–H chặt hơn)
            let tolerance = if !metal { 0.4 } else if h { 0.2 } else { 0.45 };
            let max = element(&a.s).1 + element(&b.s).1 + tolerance;
            let d = len(sub(a.p, b.p));
            d > 0.4 && d < max
        };
        if n <= 64 {
            for i in 0..n {
                for j in i + 1..n {
                    if check_pair(&atoms[i], &atoms[j]) {
                        pairs.push((i, j));
                    }
                }
            }
            return;
        }

        // Lưới băm không gian O(N) tái sử dụng bộ nhớ (không cấp phát HashMap)
        let max_cov = atoms.iter().map(|a| element(&a.s).1).fold(0.5f32, f32::max);
        let inv_cell = 1.0 / (2.0 * max_cov + 0.45).max(2.0);
        let table_size = (n * 2).next_power_of_two();
        let mask = (table_size - 1) as u32;
        self.head.resize(table_size, u32::MAX);
        self.head.fill(u32::MAX);
        self.next.resize(n, u32::MAX);
        self.cell.resize(n, [0; 3]);

        #[inline]
        fn hash_cell(c: [i32; 3], mask: u32) -> usize {
            let h = (c[0] as u32).wrapping_mul(73_856_093)
                ^ (c[1] as u32).wrapping_mul(19_349_663)
                ^ (c[2] as u32).wrapping_mul(83_492_791);
            (h & mask) as usize
        }

        for i in 0..n {
            let p = atoms[i].p;
            let c = [
                (p[0] * inv_cell).floor() as i32,
                (p[1] * inv_cell).floor() as i32,
                (p[2] * inv_cell).floor() as i32,
            ];
            self.cell[i] = c;
            let bucket = hash_cell(c, mask);
            self.next[i] = self.head[bucket];
            self.head[bucket] = i as u32;
        }

        for i in 0..n {
            let [cx, cy, cz] = self.cell[i];
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        let nc = [cx + dx, cy + dy, cz + dz];
                        let mut cur = self.head[hash_cell(nc, mask)];
                        while cur != u32::MAX {
                            let j = cur as usize;
                            cur = self.next[j];
                            if j <= i || self.cell[j] != nc {
                                continue;
                            }
                            if check_pair(&atoms[i], &atoms[j]) {
                                pairs.push((i, j));
                            }
                        }
                    }
                }
            }
        }
        pairs.sort_unstable();
    }
}
