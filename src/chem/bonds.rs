//! Nhận diện bậc liên kết. Liên kết với kim loại luôn là liên kết đơn và không tính vào hóa trị phối tử.
use crate::chem::{dot, is_metal, len, sub, Atom};

#[derive(Clone, Copy, PartialEq)]
pub enum Method { Valence, Length, Single, File }

pub struct Bond {
    pub a: usize,
    pub b: usize,
    pub order: u8,
    pub aromatic: bool,
    pub dative: bool,
    /// Hướng (3D) đặt nét thứ hai; bằng 0 nếu không xác định
    pub side: [f32; 3],
}

type Adj = Vec<Vec<(usize, usize)>>; // (nguyên tử kề, chỉ số liên kết)

pub fn perceive(atoms: &[Atom], pairs: &[(usize, usize)], file: &[(usize, usize, u8)], method: Method) -> Vec<Bond> {
    let listed: Vec<(usize, usize)> = if method == Method::File { file.iter().map(|f| (f.0, f.1)).collect() } else { pairs.to_vec() };
    let mut bonds: Vec<Bond> = listed.iter()
        .map(|&(a, b)| Bond { a, b, order: 1, aromatic: false, dative: false, side: [0.0; 3] }).collect();
    let mut adj: Adj = vec![vec![]; atoms.len()]; // không gồm kim loại
    for (n, b) in bonds.iter().enumerate() {
        if is_metal(&atoms[b.a].s) || is_metal(&atoms[b.b].s) { continue; }
        adj[b.a].push((b.b, n));
        adj[b.b].push((b.a, n));
    }
    let rings = rings(&adj);
    match method {
        Method::Single => return bonds,
        Method::File => {
            // Liên kết thơm cần dạng Kekulé: suy ra theo hóa trị, còn lại lấy đúng theo file
            let mut ring: Adj = vec![vec![]; atoms.len()]; // chỉ gồm liên kết thơm
            for (n, f) in file.iter().enumerate().filter(|(_, f)| f.2 == 4) {
                ring[f.0].push((f.1, n));
                ring[f.1].push((f.0, n));
            }
            let need = (0..atoms.len()).map(|i| {
                let exo = adj[i].iter().any(|&(_, n)| file[n].2 == 2);
                u8::from(!ring[i].is_empty() && !exo && !matches!(atoms[i].s.as_str(), "O" | "S"))
            }).collect();
            solve(&ring, need, &mut bonds);
            for (b, f) in bonds.iter_mut().zip(file) {
                if f.2 == 4 { b.aromatic = true; } else { b.order = f.2; }
            }
        }
        Method::Valence => {
            by_valence(atoms, &adj, &mut bonds);
            // Hückel: vòng phẳng 5/6 cạnh có 6 electron pi
            let found: Vec<&Vec<usize>> = rings.iter().filter(|r| {
                planar(atoms, r) && r.iter().map(|&i| {
                    let double = adj[i].iter().find(|&&(_, n)| bonds[n].order == 2);
                    match double {
                        Some(&(j, _)) => u8::from(r.contains(&j) || atoms[j].s == "C"),
                        None if matches!(atoms[i].s.as_str(), "N" | "O" | "S") => 2,
                        None => 0,
                    }
                }).sum::<u8>() == 6
            }).collect();
            for r in found { mark(&adj, &mut bonds, r); }
        }
        Method::Length => {
            for b in bonds.iter_mut() {
                if is_metal(&atoms[b.a].s) || is_metal(&atoms[b.b].s) { continue; }
                let d = len(sub(atoms[b.a].p, atoms[b.b].p));
                let mut e = [atoms[b.a].s.as_str(), atoms[b.b].s.as_str()];
                e.sort();
                // (ngưỡng liên kết ba, ngưỡng liên kết đôi), đơn vị Å
                let (t, db) = match e {
                    ["C", "C"] => (1.25, 1.37), ["C", "N"] => (1.22, 1.32), ["C", "O"] => (1.17, 1.27),
                    ["N", "N"] => (1.15, 1.30), ["N", "O"] => (0.0, 1.30), ["C", "S"] => (0.0, 1.70),
                    ["O", "S"] | ["O", "P"] => (0.0, 1.55), _ => (0.0, 0.0),
                };
                b.order = if d < t { 3 } else if d < db { 2 } else { 1 };
            }
            for r in &rings {
                let ok = planar(atoms, r) && (0..r.len()).all(|k| {
                    let (i, j) = (r[k], r[(k + 1) % r.len()]);
                    let d = len(sub(atoms[i].p, atoms[j].p));
                    d > 1.28 && d < 1.45 && atoms[i].s != "H"
                });
                if ok { mark(&adj, &mut bonds, r); }
            }
        }
    }
    // Vị trí nét phụ: hướng về tâm vòng, nếu không thì về phía một nhóm thế
    for b in bonds.iter_mut().filter(|b| b.order > 1 || b.aromatic) {
        let (pa, pb) = (atoms[b.a].p, atoms[b.b].p);
        let target = rings.iter().find(|r| r.contains(&b.a) && r.contains(&b.b)).map(|r| {
            let mut c = [0.0; 3];
            for &i in r { for k in 0..3 { c[k] += atoms[i].p[k] / r.len() as f32; } }
            c
        }).or_else(|| adj[b.a].iter().chain(&adj[b.b]).map(|x| x.0).find(|&i| i != b.a && i != b.b).map(|i| atoms[i].p));
        let Some(t) = target else { continue };
        let axis = sub(pb, pa);
        let v = sub(t, pa);
        let along = dot(v, axis) / dot(axis, axis);
        let side = [v[0] - along * axis[0], v[1] - along * axis[1], v[2] - along * axis[2]];
        let l = len(side);
        if l > 0.3 && b.order < 3 { b.side = side.map(|x| x / l); }
    }
    bonds
}

fn mark(adj: &Adj, bonds: &mut [Bond], ring: &[usize]) {
    for k in 0..ring.len() {
        let next = ring[(k + 1) % ring.len()];
        if let Some(&(_, n)) = adj[ring[k]].iter().find(|x| x.0 == next) { bonds[n].aromatic = true; }
    }
}

/// Các vòng 5 và 6 cạnh, mỗi vòng liệt kê một lần
fn rings(adj: &Adj) -> Vec<Vec<usize>> {
    fn walk(adj: &Adj, path: &mut Vec<usize>, out: &mut Vec<Vec<usize>>) {
        let (start, last) = (path[0], path[path.len() - 1]);
        for &(j, _) in &adj[last] {
            if j == start && path.len() >= 5 && path[1] < last {
                out.push(path.clone());
            } else if j > start && path.len() < 6 && !path.contains(&j) {
                path.push(j);
                walk(adj, path, out);
                path.pop();
            }
        }
    }
    let mut out = vec![];
    for i in 0..adj.len() { walk(adj, &mut vec![i], &mut out); }
    out
}

fn planar(atoms: &[Atom], r: &[usize]) -> bool {
    let cross = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    let o = atoms[r[0]].p;
    let n = cross(sub(atoms[r[1]].p, o), sub(atoms[r[r.len() - 2]].p, o));
    r.iter().all(|&i| (dot(sub(atoms[i].p, o), n) / len(n)).abs() < 0.25)
}

/// Phân bổ liên kết bội sao cho nhiều nguyên tử đạt đủ hóa trị nhất (quay lui)
fn by_valence(atoms: &[Atom], adj: &Adj, bonds: &mut [Bond]) {
    let need: Vec<u8> = atoms.iter().enumerate().map(|(i, a)| {
        let deg = adj[i].len() as u8;
        let terminal = |j: usize| adj[j].len() == 1;
        let val = match a.s.as_str() {
            "C" => 4,
            // N+ trong isocyanide (R-N≡C) và nhóm nitro
            "N" if deg == 2 && adj[i].iter().any(|&(j, _)| atoms[j].s == "C" && terminal(j)) => 4,
            "N" if deg == 3 && adj[i].iter().filter(|&&(j, _)| atoms[j].s == "O" && terminal(j)).count() == 2 => 4,
            "N" => 3,
            "O" => 2,
            "S" if deg > 2 => 6,
            "S" => 2,
            "P" if deg == 4 => 5,
            _ => deg,
        };
        // Carbon cuối mạch gắn với N hoặc O (isocyanide, CO) nhận liên kết ba
        val.saturating_sub(deg).min(if a.s == "H" { 0 } else { 3 })
    }).collect();
    solve(adj, need, bonds);
}

/// Gán thêm bậc cho các liên kết sao cho đáp ứng nhiều nhất `need` của từng nguyên tử
fn solve(adj: &Adj, mut need: Vec<u8>, bonds: &mut [Bond]) {
    // Giải riêng từng nhóm nguyên tử chưa bão hòa liền nhau trên lát cắt liên kết cục bộ (O(N + B))
    let mut seen = vec![false; need.len()];
    let mut bond_slot = vec![usize::MAX; bonds.len()];
    let mut group = Vec::new();
    let mut group_bonds = Vec::new();
    let mut local_order = Vec::new();
    let mut best_order = Vec::new();

    for s in 0..need.len() {
        if need[s] == 0 || seen[s] { continue; }
        group.clear();
        group.push(s);
        seen[s] = true;
        let mut k = 0;
        while k < group.len() {
            for &(j, _) in &adj[group[k]] {
                if need[j] > 0 && !seen[j] { seen[j] = true; group.push(j); }
            }
            k += 1;
        }
        group_bonds.clear();
        for &u in &group {
            for &(v, bi) in &adj[u] {
                if u < v && need[v] > 0 && bond_slot[bi] == usize::MAX {
                    bond_slot[bi] = group_bonds.len();
                    group_bonds.push(bi);
                }
            }
        }
        if !group_bonds.is_empty() {
            local_order.clear();
            local_order.resize(group_bonds.len(), 0);
            best_order.clear();
            best_order.resize(group_bonds.len(), 0);
            let mut best_score = 0u32;
            let mut steps = 0u32;
            search(
                adj,
                &bond_slot,
                &group,
                &mut need,
                &mut local_order,
                0,
                &mut best_score,
                &mut best_order,
                &mut steps,
            );
            for (li, &bi) in group_bonds.iter().enumerate() {
                bonds[bi].order += best_order[li];
                bond_slot[bi] = usize::MAX;
            }
        }
        for &i in &group { need[i] = 0; }
    }
}

#[allow(clippy::too_many_arguments)]
fn search(
    adj: &Adj,
    bond_slot: &[usize],
    group: &[usize],
    need: &mut [u8],
    order: &mut [u8],
    score: u32,
    best_score: &mut u32,
    best_order: &mut [u8],
    steps: &mut u32,
) {
    *steps += 1;
    if score > *best_score {
        *best_score = score;
        best_order.copy_from_slice(order);
    }
    let left: u32 = group.iter().map(|&i| need[i] as u32).sum();
    if *steps > 200_000 || score + left / 2 <= *best_score { return; }
    // Chọn nguyên tử ít lựa chọn nhất trước
    let options = |i: usize, need: &[u8]| adj[i].iter().filter(|x| need[x.0] > 0).count();
    let Some(i) = group.iter().copied().filter(|&i| need[i] > 0 && options(i, need) > 0).min_by_key(|&i| options(i, need)) else { return };
    for &(j, n) in &adj[i] {
        let li = bond_slot[n];
        if li == usize::MAX { continue; }
        let m = need[i].min(need[j]).min(2);
        if m == 0 { continue; }
        need[i] -= m; need[j] -= m; order[li] += m;
        search(adj, bond_slot, group, need, order, score + m as u32, best_score, best_order, steps);
        need[i] += m; need[j] += m; order[li] -= m;
    }
    let keep = need[i];
    need[i] = 0;
    search(adj, bond_slot, group, need, order, score, best_score, best_order, steps);
    need[i] = keep;
}
