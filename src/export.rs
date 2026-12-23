//! Xuất ảnh PNG độ phân giải cao (300 DPI), dữ liệu CSV và lưu tọa độ ra định dạng XYZ, MOL, MOL2, CIF, PDB
use crate::bonds::Bond;
use crate::trajectory::{EnergyUnit, Trajectory};
use crate::vibrations::Vibrations;
use crate::Atom;
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

/// Mã hóa bộ đệm màu `0x00RRGGBB` thành ảnh PNG RGB theo mật độ `dpi` (nén zlib/DEFLATE thuần Rust)
pub fn encode_png(w: u32, h: u32, px: &[u32], dpi: u32) -> Vec<u8> {
    assert_eq!(px.len(), (w as usize) * (h as usize));
    let row_bytes = (w as usize) * 3;
    let mut filtered = Vec::with_capacity((row_bytes + 1) * h as usize);
    for y in 0..h as usize {
        // Bộ lọc Sub (1): lưu hiệu với điểm ảnh ngay bên trái để tối ưu nén vùng nền và chuyển sắc
        filtered.push(1);
        let row = &px[y * w as usize..(y + 1) * w as usize];
        let (mut pr, mut pg, mut pb) = (0u8, 0u8, 0u8);
        for &c in row {
            let (r, g, b) = ((c >> 16 & 255) as u8, (c >> 8 & 255) as u8, (c & 255) as u8);
            filtered.push(r.wrapping_sub(pr));
            filtered.push(g.wrapping_sub(pg));
            filtered.push(b.wrapping_sub(pb));
            (pr, pg, pb) = (r, g, b);
        }
    }

    let idat = zlib_compress(&filtered);
    let mut out = Vec::with_capacity(idat.len() + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = 8; // 8-bit mỗi kênh
    ihdr[9] = 2; // RGB
    push_chunk(&mut out, *b"IHDR", &ihdr);

    // Khai báo mật độ điểm ảnh (pixel/mét = dpi / 0.0254) cho ảnh xuất bản
    let ppm = ((dpi.max(1) as f64) / 0.0254).round() as u32;
    let mut phys = [0u8; 9];
    phys[0..4].copy_from_slice(&ppm.to_be_bytes());
    phys[4..8].copy_from_slice(&ppm.to_be_bytes());
    phys[8] = 1; // đơn vị: mét
    push_chunk(&mut out, *b"pHYs", &phys);

    push_chunk(&mut out, *b"IDAT", &idat);
    push_chunk(&mut out, *b"IEND", &[]);
    out
}

pub fn save_png(path: &Path, w: u32, h: u32, px: &[u32], dpi: u32) -> Result<(), String> {
    let bytes = encode_png(w, h, px, dpi);
    std::fs::write(path, bytes).map_err(|e| format!("Failed to write PNG: {e}"))
}

fn push_chunk(out: &mut Vec<u8>, tag: [u8; 4], data: &[u8]) {
    out.extend_from_slice(&(data.len() as u32).to_be_bytes());
    out.extend_from_slice(&tag);
    out.extend_from_slice(data);
    let mut crc = 0xffff_ffffu32;
    for &b in tag.iter().chain(data.iter()) {
        crc ^= b as u32;
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xedb8_8320 } else { crc >> 1 };
        }
    }
    out.extend_from_slice(&(!crc).to_be_bytes());
}

struct BitWriter {
    out: Vec<u8>,
    buf: u32,
    nbits: u8,
}

impl BitWriter {
    fn new(cap: usize) -> Self { Self { out: Vec::with_capacity(cap), buf: 0, nbits: 0 } }
    fn put_bits(&mut self, val: u32, count: u8) {
        self.buf |= val << self.nbits;
        self.nbits += count;
        while self.nbits >= 8 {
            self.out.push((self.buf & 0xff) as u8);
            self.buf >>= 8;
            self.nbits -= 8;
        }
    }
    fn put_huff(&mut self, code: u32, bits: u8) {
        let rev = code.reverse_bits() >> (32 - bits);
        self.put_bits(rev, bits);
    }
    fn emit_litlen(&mut self, sym: u16) {
        match sym {
            0..=143 => self.put_huff(0x30 + sym as u32, 8),
            144..=255 => self.put_huff(0x190 + (sym - 144) as u32, 9),
            256..=279 => self.put_huff((sym - 256) as u32, 7),
            _ => self.put_huff(0xc0 + (sym - 280) as u32, 8),
        }
    }
    fn finish(mut self) -> Vec<u8> {
        if self.nbits > 0 { self.out.push((self.buf & 0xff) as u8); }
        self.out
    }
}

const LEN_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
    35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258,
];
const LEN_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
    3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
const DIST_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
    257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
const DIST_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
    7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13,
];

/// Nén zlib (RFC 1950) dùng DEFLATE Fixed-Huffman + LZ77 (RFC 1951)
fn zlib_compress(data: &[u8]) -> Vec<u8> {
    let mut bw = BitWriter::new(data.len() / 4 + 64);
    bw.out.push(0x78);
    bw.out.push(0x01);
    // BFINAL=1, BTYPE=01 (Fixed Huffman)
    bw.put_bits(0b011, 3);

    const HASH_BITS: usize = 15;
    const HASH_MASK: usize = (1 << HASH_BITS) - 1;
    let mut head = vec![u32::MAX; 1 << HASH_BITS];
    let hash3 = |i: usize| -> usize {
        let v = ((data[i] as usize) << 10) ^ ((data[i + 1] as usize) << 5) ^ (data[i + 2] as usize);
        v & HASH_MASK
    };

    let n = data.len();
    let mut i = 0;
    while i < n {
        let mut best_len = 0usize;
        let mut best_dist = 0usize;
        let max_len = (n - i).min(258);

        if max_len >= 3 {
            // Ưu tiên kiểm tra lặp byte liền kề (d=1) và lặp pixel (d=3) rồi mới tra bảng băm
            let h = hash3(i);
            let prev = head[h];
            head[h] = i as u32;

            let mut candidates = [0usize; 3];
            let mut ncand = 0;
            if i >= 1 && data[i - 1] == data[i] {
                candidates[ncand] = 1;
                ncand += 1;
            }
            if i >= 3 && data[i - 3] == data[i] && data[i - 2] == data[i + 1] && data[i - 1] == data[i + 2] {
                candidates[ncand] = 3;
                ncand += 1;
            }
            if prev != u32::MAX {
                let d = i - prev as usize;
                if d >= 1 && d <= 32768 {
                    candidates[ncand] = d;
                    ncand += 1;
                }
            }
            for &d in &candidates[..ncand] {
                let mut l = 0;
                while l < max_len && data[i - d + l] == data[i + l] { l += 1; }
                if l >= 3 && l > best_len {
                    best_len = l;
                    best_dist = d;
                    if l == max_len { break; }
                }
            }
        }

        if best_len >= 3 {
            let li = (0..29).rev().find(|&k| best_len as u16 >= LEN_BASE[k]).unwrap();
            bw.emit_litlen(257 + li as u16);
            if LEN_EXTRA[li] > 0 {
                bw.put_bits((best_len as u16 - LEN_BASE[li]) as u32, LEN_EXTRA[li]);
            }
            let di = (0..30).rev().find(|&k| best_dist as u16 >= DIST_BASE[k]).unwrap();
            bw.put_huff(di as u32, 5);
            if DIST_EXTRA[di] > 0 {
                bw.put_bits((best_dist as u16 - DIST_BASE[di]) as u32, DIST_EXTRA[di]);
            }
            // Cập nhật nhanh bảng băm cho các vị trí lân cận
            let end = (i + best_len).min(n.saturating_sub(2));
            for j in (i + 1)..end.min(i + 4) {
                head[hash3(j)] = j as u32;
            }
            i += best_len;
        } else {
            bw.emit_litlen(data[i] as u16);
            i += 1;
        }
    }

    bw.emit_litlen(256); // End of block
    let mut out = bw.finish();
    out.extend_from_slice(&adler32(data).to_be_bytes());
    out
}

fn adler32(data: &[u8]) -> u32 {
    let (mut s1, mut s2) = (1u32, 0u32);
    for chunk in data.chunks(5552) {
        for &b in chunk {
            s1 += b as u32;
            s2 += s1;
        }
        s1 %= 65521;
        s2 %= 65521;
    }
    (s2 << 16) | s1
}

// ============================================================================
// Xuất tọa độ: XYZ, MOL, MOL2, CIF, PDB
// ============================================================================

fn world_pos(a: &Atom, origin: [f32; 3]) -> [f32; 3] {
    [a.p[0] + origin[0], a.p[1] + origin[1], a.p[2] + origin[2]]
}

pub fn format_xyz(atoms: &[Atom], origin: [f32; 3]) -> String {
    let mut s = format!("{}\nExported by CMDView\n", atoms.len());
    for a in atoms {
        let p = world_pos(a, origin);
        let _ = writeln!(s, "{:<4} {:14.8} {:14.8} {:14.8}", a.s, p[0], p[1], p[2]);
    }
    s
}

pub fn format_mol(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = String::from("CMDView\n  CMDView\n\n");
    if atoms.len() <= 999 && bonds.len() <= 999 {
        let _ = writeln!(s, "{:3}{:3}  0  0  0  0  0  0  0  0999 V2000", atoms.len(), bonds.len());
        for a in atoms {
            let p = world_pos(a, origin);
            let _ = writeln!(
                s,
                "{:10.4}{:10.4}{:10.4} {:<3} 0  0  0  0  0  0  0  0  0  0  0  0",
                p[0], p[1], p[2], a.s
            );
        }
        for b in bonds {
            let order = if b.aromatic { 4 } else { b.order.clamp(1, 3) };
            let _ = writeln!(s, "{:3}{:3}{:3}  0  0  0  0", b.a + 1, b.b + 1, order);
        }
        s.push_str("M  END\n");
    } else {
        s.push_str("  0  0  0  0  0  0  0  0  0  0999 V3000\n");
        s.push_str("M  V30 BEGIN CTAB\n");
        let _ = writeln!(s, "M  V30 COUNTS {} {} 0 0 0", atoms.len(), bonds.len());
        s.push_str("M  V30 BEGIN ATOM\n");
        for (i, a) in atoms.iter().enumerate() {
            let p = world_pos(a, origin);
            let _ = writeln!(s, "M  V30 {} {} {:.4} {:.4} {:.4} 0", i + 1, a.s, p[0], p[1], p[2]);
        }
        s.push_str("M  V30 END ATOM\nM  V30 BEGIN BOND\n");
        for (i, b) in bonds.iter().enumerate() {
            let order = if b.aromatic { 4 } else { b.order.clamp(1, 3) };
            let _ = writeln!(s, "M  V30 {} {} {} {}", i + 1, order, b.a + 1, b.b + 1);
        }
        s.push_str("M  V30 END BOND\nM  V30 END CTAB\nM  END\n");
    }
    s
}

pub fn format_mol2(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = format!(
        "@<TRIPOS>MOLECULE\nCMDView\n {} {} 0 0 0\nSMALL\nNO_CHARGES\n\n@<TRIPOS>ATOM\n",
        atoms.len(),
        bonds.len()
    );
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let label = format!("{}{}", a.s, i + 1);
        let _ = writeln!(
            s,
            "{:>7} {:<8} {:10.4} {:10.4} {:10.4} {:<8} 1 MOL1        0.0000",
            i + 1, label, p[0], p[1], p[2], a.s
        );
    }
    s.push_str("@<TRIPOS>BOND\n");
    for (i, b) in bonds.iter().enumerate() {
        let typ = if b.aromatic { "ar" } else if b.order == 2 { "2" } else if b.order == 3 { "3" } else { "1" };
        let _ = writeln!(s, "{:>6} {:>5} {:>5} {}", i + 1, b.a + 1, b.b + 1, typ);
    }
    s
}

pub fn format_cif(atoms: &[Atom], origin: [f32; 3]) -> String {
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for a in atoms {
        let p = world_pos(a, origin);
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    if atoms.is_empty() {
        min = [0.0; 3];
        max = [0.0; 3];
    }
    let cell = [0, 1, 2].map(|k| ((max[k] - min[k]) + 10.0).max(10.0));
    let mut s = format!(
        "data_CMDView\n\
_symmetry_space_group_name_H-M   'P 1'\n\
_cell_length_a                   {:.5}\n\
_cell_length_b                   {:.5}\n\
_cell_length_c                   {:.5}\n\
_cell_angle_alpha                90.00000\n\
_cell_angle_beta                 90.00000\n\
_cell_angle_gamma                90.00000\n\
loop_\n\
_symmetry_equiv_pos_as_xyz\n\
  'x, y, z'\n\
loop_\n\
_atom_site_label\n\
_atom_site_type_symbol\n\
_atom_site_fract_x\n\
_atom_site_fract_y\n\
_atom_site_fract_z\n",
        cell[0], cell[1], cell[2]
    );
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let f = [0, 1, 2].map(|k| (p[k] - min[k] + 5.0) / cell[k]);
        let label = format!("{}{}", a.s, i + 1);
        let _ = writeln!(s, "  {:<6} {:<4} {:10.6} {:10.6} {:10.6}", label, a.s, f[0], f[1], f[2]);
    }
    s
}

pub fn format_pdb(atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> String {
    let mut s = String::from("REMARK   Exported by CMDView\n");
    for (i, a) in atoms.iter().enumerate() {
        let p = world_pos(a, origin);
        let serial = (i + 1) % 100_000;
        let name = if a.s.len() == 1 { format!(" {:<3}", a.s) } else { format!("{:<4}", &a.s[..a.s.len().min(4)]) };
        let elem = &a.s[..a.s.len().min(2)];
        let _ = writeln!(
            s,
            "HETATM{:>5} {:4} MOL A   1    {:8.3}{:8.3}{:8.3}  1.00  0.00          {:>2}",
            serial, name, p[0], p[1], p[2], elem
        );
    }
    if atoms.len() <= 99_999 {
        let mut adj: Vec<Vec<usize>> = vec![vec![]; atoms.len()];
        for b in bonds {
            adj[b.a].push(b.b + 1);
            adj[b.b].push(b.a + 1);
        }
        for (i, nbrs) in adj.iter().enumerate() {
            for chunk in nbrs.chunks(4) {
                let _ = write!(s, "CONECT{:>5}", i + 1);
                for &j in chunk {
                    let _ = write!(s, "{:>5}", j);
                }
                s.push('\n');
            }
        }
    }
    s.push_str("END\n");
    s
}

pub fn save_structure(path: &Path, atoms: &[Atom], bonds: &[Bond], origin: [f32; 3]) -> Result<(), String> {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("xyz").to_lowercase();
    let content = match ext.as_str() {
        "mol" | "sdf" => format_mol(atoms, bonds, origin),
        "mol2" => format_mol2(atoms, bonds, origin),
        "cif" | "mmcif" => format_cif(atoms, origin),
        "pdb" | "ent" => format_pdb(atoms, bonds, origin),
        _ => format_xyz(atoms, origin),
    };
    std::fs::write(path, content).map_err(|e| format!("Failed to write file: {e}"))
}

fn csv_escape(s: &str) -> String {
    if s.contains([',', '"', '\n', '\r']) {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Ghi chuỗi điểm năng lượng (Optimization / IRC / Scan / Trajectory) theo luồng CSV (không cấp phát chuỗi lớn)
pub fn write_trajectory_csv<W: std::io::Write>(w: &mut W, traj: &Trajectory) -> std::io::Result<()> {
    let ref_e = traj.min_energy_eh();
    writeln!(w, "Point,Step,X_Value,Energy_Hartree,Rel_Energy_kcal_mol,Rel_Energy_kJ_mol,Label")?;
    for i in 0..traj.len() {
        let step = traj.step(i);
        let x_val = traj.x_val(i);
        let label = traj.label(i).map(csv_escape).unwrap_or_default();
        if traj.has_energy {
            let energy_eh = traj.energy(i);
            let kcal = EnergyUnit::KcalMol.convert(energy_eh, ref_e);
            let kj = EnergyUnit::KjMol.convert(energy_eh, ref_e);
            writeln!(
                w,
                "{},{},{:.6},{:.8},{:.6},{:.6},{}",
                i + 1, step, x_val, energy_eh, kcal, kj, label
            )?;
        } else {
            writeln!(w, "{},{},{:.6},,,,{}", i + 1, step, x_val, label)?;
        }
    }
    Ok(())
}

/// Xuất chuỗi điểm năng lượng thành chuỗi CSV (dùng cho test / file nhỏ)
#[cfg(test)]
pub fn format_trajectory_csv(traj: &Trajectory) -> String {
    let mut buf = Vec::new();
    let _ = write_trajectory_csv(&mut buf, traj);
    String::from_utf8(buf).unwrap_or_default()
}

pub fn save_trajectory_csv(path: &Path, traj: &Trajectory) -> Result<(), String> {
    let file = std::fs::File::create(path).map_err(|e| format!("Failed to create CSV: {e}"))?;
    let mut writer = std::io::BufWriter::new(file);
    write_trajectory_csv(&mut writer, traj).map_err(|e| format!("Failed to write CSV: {e}"))
}

/// Xuất bảng tần số dao động (gốc & đã nhân hệ số scale) và cường độ IR ra file CSV
pub fn format_vibrations_csv(vib: &Vibrations, scale_factor: f32) -> String {
    let mut s = String::from("Mode,Frequency_cm-1,Scaled_Freq_cm-1,Symmetry,IR_Intensity_km_mol\n");
    for m in &vib.modes {
        let ir = m.ir_intensity.map(|v| format!("{v:.4}")).unwrap_or_default();
        let scaled = m.freq_cm1 * scale_factor;
        let _ = writeln!(s, "{},{:.4},{:.4},{},{}", m.index, m.freq_cm1, scaled, csv_escape(&m.symmetry), ir);
    }
    s
}

pub fn save_vibrations_csv(path: &Path, vib: &Vibrations, scale_factor: f32) -> Result<(), String> {
    let content = format_vibrations_csv(vib, scale_factor);
    std::fs::write(path, content).map_err(|e| format!("Failed to write CSV: {e}"))
}

// ============================================================================
// Hộp thoại lưu file gốc theo từng hệ điều hành (không cần thư viện ngoài)
// ============================================================================

pub enum SaveDialog {
    Png,
    Structure,
    Csv,
    VibCsv,
    IrPng,
}

pub fn pick_save_path(kind: SaveDialog, source_path: Option<&Path>) -> Option<PathBuf> {
    let dir = source_path
        .and_then(|p| p.parent())
        .filter(|p| !p.as_os_str().is_empty())
        .map(PathBuf::from)
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."));
    let stem = source_path
        .and_then(|p| p.file_stem())
        .and_then(|s| s.to_str())
        .unwrap_or("structure");
    let default_name = match kind {
        SaveDialog::Png => format!("{stem}.png"),
        SaveDialog::Structure => format!("{stem}_export.xyz"),
        SaveDialog::Csv => format!("{stem}_energy.csv"),
        SaveDialog::VibCsv => format!("{stem}_vibrations.csv"),
        SaveDialog::IrPng => format!("{stem}_ir.png"),
    };
    pick_save_path_platform(kind, &dir, &default_name)
}

#[cfg(windows)]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    use std::ffi::c_void;

    #[repr(C)]
    struct OpenFileNameW {
        l_struct_size: u32,
        hwnd_owner: *mut c_void,
        h_instance: *mut c_void,
        lpstr_filter: *const u16,
        lpstr_custom_filter: *mut u16,
        n_max_cust_filter: u32,
        n_filter_index: u32,
        lpstr_file: *mut u16,
        n_max_file: u32,
        lpstr_file_title: *mut u16,
        n_max_file_title: u32,
        lpstr_initial_dir: *const u16,
        lpstr_title: *const u16,
        flags: u32,
        n_file_offset: u16,
        n_file_extension: u16,
        lpstr_def_ext: *const u16,
        l_cust_data: isize,
        lpfn_hook: *const c_void,
        lp_template_name: *const u16,
        pv_reserved: *mut c_void,
        dw_reserved: u32,
        flags_ex: u32,
    }

    #[link(name = "comdlg32")]
    unsafe extern "system" {
        fn GetSaveFileNameW(ofn: *mut OpenFileNameW) -> i32;
    }

    let wide = |s: &str| s.encode_utf16().chain([0]).collect::<Vec<u16>>();
    let (filter_pairs, title_str, def_ext_str): (&[(&str, &str)], &str, &str) = match kind {
        SaveDialog::Png => (
            &[("PNG Image (*.png)", "*.png")],
            "Export Publication PNG",
            "png",
        ),
        SaveDialog::Structure => (
            &[
                ("XYZ (*.xyz)", "*.xyz"),
                ("MDL Molfile (*.mol)", "*.mol"),
                ("Tripos MOL2 (*.mol2)", "*.mol2"),
                ("CIF (*.cif)", "*.cif"),
                ("PDB (*.pdb)", "*.pdb"),
            ],
            "Save Coordinates",
            "xyz",
        ),
        SaveDialog::Csv => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export Energy CSV",
            "csv",
        ),
        SaveDialog::VibCsv => (
            &[("CSV Data (*.csv)", "*.csv")],
            "Export Vibrations CSV",
            "csv",
        ),
        SaveDialog::IrPng => (
            &[("PNG Image (*.png)", "*.png")],
            "Export IR Spectrum PNG",
            "png",
        ),
    };
    let mut filter = Vec::<u16>::new();
    for &(desc, pat) in filter_pairs {
        filter.extend(desc.encode_utf16());
        filter.push(0);
        filter.extend(pat.encode_utf16());
        filter.push(0);
    }
    filter.push(0);

    let mut file_buf = vec![0u16; 32768];
    let def_w: Vec<u16> = default_name.encode_utf16().collect();
    let copy_len = def_w.len().min(file_buf.len() - 1);
    file_buf[..copy_len].copy_from_slice(&def_w[..copy_len]);

    let init_dir = wide(&dir.to_string_lossy());
    let title = wide(title_str);
    let def_ext = wide(def_ext_str);

    // OFN_OVERWRITEPROMPT | OFN_NOCHANGEDIR | OFN_PATHMUSTEXIST | OFN_EXPLORER
    let flags = 0x0000_0002 | 0x0000_0008 | 0x0000_0800 | 0x0008_0000;
    let mut ofn = OpenFileNameW {
        l_struct_size: std::mem::size_of::<OpenFileNameW>() as u32,
        hwnd_owner: std::ptr::null_mut(),
        h_instance: std::ptr::null_mut(),
        lpstr_filter: filter.as_ptr(),
        lpstr_custom_filter: std::ptr::null_mut(),
        n_max_cust_filter: 0,
        n_filter_index: 1,
        lpstr_file: file_buf.as_mut_ptr(),
        n_max_file: file_buf.len() as u32,
        lpstr_file_title: std::ptr::null_mut(),
        n_max_file_title: 0,
        lpstr_initial_dir: init_dir.as_ptr(),
        lpstr_title: title.as_ptr(),
        flags,
        n_file_offset: 0,
        n_file_extension: 0,
        lpstr_def_ext: def_ext.as_ptr(),
        l_cust_data: 0,
        lpfn_hook: std::ptr::null(),
        lp_template_name: std::ptr::null(),
        pv_reserved: std::ptr::null_mut(),
        dw_reserved: 0,
        flags_ex: 0,
    };

    let ok = unsafe { GetSaveFileNameW(&mut ofn) };
    if ok == 0 { return None; }
    let end = file_buf.iter().position(|&c| c == 0).unwrap_or(file_buf.len());
    let mut path = PathBuf::from(String::from_utf16_lossy(&file_buf[..end]));
    if path.extension().is_none() {
        let ext = match kind {
            SaveDialog::Png | SaveDialog::IrPng => "png",
            SaveDialog::Csv | SaveDialog::VibCsv => "csv",
            SaveDialog::Structure => match ofn.n_filter_index {
                2 => "mol",
                3 => "mol2",
                4 => "cif",
                5 => "pdb",
                _ => "xyz",
            },
        };
        path.set_extension(ext);
    }
    Some(path)
}

#[cfg(target_os = "macos")]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let prompt = match kind {
        SaveDialog::Png => "Export Publication PNG",
        SaveDialog::Structure => "Save Coordinates (.xyz, .mol, .mol2, .cif, .pdb)",
        SaveDialog::Csv => "Export Energy CSV (.csv)",
        SaveDialog::VibCsv => "Export Vibrations CSV (.csv)",
        SaveDialog::IrPng => "Export IR Spectrum PNG (.png)",
    };
    let script = format!(
        "POSIX path of (choose file name with prompt \"{prompt}\" default name \"{default_name}\" default location POSIX file \"{}\")",
        dir.display().to_string().replace('"', "\\\"")
    );
    match std::process::Command::new("osascript").args(["-e", &script]).output() {
        Ok(out) if out.status.success() => {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            (!p.is_empty()).then(|| PathBuf::from(p))
        }
        Ok(_) => None, // Người dùng nhấn Cancel
        Err(_) => Some(dir.join(default_name)),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_save_path_platform(kind: SaveDialog, dir: &Path, default_name: &str) -> Option<PathBuf> {
    let default_full = dir.join(default_name);
    let default_str = default_full.to_string_lossy().into_owned();
    let (title, filter) = match kind {
        SaveDialog::Png => ("Export Publication PNG", "PNG Image | *.png"),
        SaveDialog::Structure => ("Save Coordinates", "Structures | *.xyz *.mol *.mol2 *.cif *.pdb"),
        SaveDialog::Csv => ("Export Energy CSV", "CSV Data | *.csv"),
        SaveDialog::VibCsv => ("Export Vibrations CSV", "CSV Data | *.csv"),
        SaveDialog::IrPng => ("Export IR Spectrum PNG", "PNG Image | *.png"),
    };
    if let Ok(out) = std::process::Command::new("zenity")
        .args([
            "--file-selection",
            "--save",
            "--confirm-overwrite",
            "--title",
            title,
            "--filename",
            &default_str,
            "--file-filter",
            filter,
        ])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None; // Người dùng nhấn Cancel
    }
    if let Ok(out) = std::process::Command::new("kdialog")
        .args(["--getsavefilename", &default_str, filter])
        .output()
    {
        if out.status.success() {
            let p = String::from_utf8_lossy(&out.stdout).trim().to_string();
            return (!p.is_empty()).then(|| PathBuf::from(p));
        }
        return None;
    }
    Some(default_full)
}
