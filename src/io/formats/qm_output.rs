//! Đọc ngược từ cuối file theo từng khối 64 KB cho output Gaussian và ORCA (.log, .out).

use super::{atom, words, Structure};
use crate::chem::Atom;
use crate::io::text::{is_dashes, read_lossy_line};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom};

pub(crate) const OUTPUT_CHUNK: usize = 64 * 1024;
const OUTPUT_OVERLAP: usize = 64;

#[derive(Clone, Copy)]
enum OutputKind {
    Gaussian,
    Orca,
}

const HEADERS: [(&[u8], OutputKind); 4] = [
    (b"Standard orientation:", OutputKind::Gaussian),
    (b"Input orientation:", OutputKind::Gaussian),
    (b"Z-Matrix orientation:", OutputKind::Gaussian),
    (b"CARTESIAN COORDINATES (ANGSTROEM)", OutputKind::Orca),
];


/// Đọc ngược từ cuối file theo từng khối `chunk_size` để trích xuất bộ tọa độ cuối cùng (Gaussian / ORCA)
pub fn parse_output_reader<R: Read + Seek>(file: &mut R, len: u64, chunk_size: usize) -> Option<Structure> {
    if len == 0 { return None; }
    let chunk_size = chunk_size.max(OUTPUT_OVERLAP);
    let mut buf = vec![0u8; chunk_size + OUTPUT_OVERLAP];
    let mut pos = len;
    let mut fallback: Option<Vec<Atom>> = None;

    while pos > 0 {
        let start = pos.saturating_sub(chunk_size as u64);
        let read_end = pos.saturating_add(OUTPUT_OVERLAP as u64).min(len);
        let buf_len = (read_end - start) as usize;
        let fresh_len = (pos - start) as usize;

        file.seek(SeekFrom::Start(start)).ok()?;
        file.read_exact(&mut buf[..buf_len]).ok()?;

        // Tìm tất cả tiêu đề khối tọa độ bắt đầu trong vùng mới đọc [0..fresh_len)
        let mut hits: Vec<(usize, OutputKind)> = vec![];
        for &(needle, kind) in &HEADERS {
            if buf_len < needle.len() { continue; }
            let limit = fresh_len.min(buf_len - needle.len() + 1);
            let first = needle[0];
            let mut i = 0;
            while i < limit {
                if buf[i] == first && buf[i..i + needle.len()] == *needle {
                    hits.push((i, kind));
                    i += needle.len();
                } else {
                    i += 1;
                }
            }
        }
        // Duyệt từ dưới lên trên (offset lớn nhất trước)
        hits.sort_by(|a, b| b.0.cmp(&a.0));

        for (idx, kind) in hits {
            let offset = start + idx as u64;
            if let Some((atoms, complete)) = parse_block_at(file, offset, kind) {
                if !atoms.is_empty() {
                    if complete {
                        return Some(Structure { atoms, bonds: vec![], cell: None });
                    }
                    if fallback.is_none() {
                        fallback = Some(atoms);
                    }
                }
            }
        }
        pos = start;
    }
    fallback.map(|atoms| Structure { atoms, bonds: vec![], cell: None })
}

fn parse_block_at<R: Read + Seek>(file: &mut R, offset: u64, kind: OutputKind) -> Option<(Vec<Atom>, bool)> {
    file.seek(SeekFrom::Start(offset)).ok()?;
    let mut reader = BufReader::new(file);
    match kind {
        OutputKind::Gaussian => parse_gaussian_block(&mut reader),
        OutputKind::Orca => parse_orca_block(&mut reader),
    }
}

fn parse_gaussian_block<R: BufRead>(reader: &mut R) -> Option<(Vec<Atom>, bool)> {
    let mut raw = Vec::new();
    let header = read_lossy_line(reader, &mut raw)?;
    if !matches!(
        header.trim(),
        "Standard orientation:" | "Input orientation:" | "Z-Matrix orientation:"
    ) {
        return None;
    }
    // Bỏ qua 2 dòng phân cách '-----' bao quanh tiêu đề cột
    let mut dashes = 0;
    for _ in 0..6 {
        let line = read_lossy_line(reader, &mut raw)?;
        if is_dashes(&line) {
            dashes += 1;
            if dashes == 2 { break; }
        }
    }
    if dashes < 2 { return None; }

    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        if is_dashes(&line) {
            return (!atoms.is_empty()).then_some((atoms, true));
        }
        let w = words(&line);
        let parsed = match w[..] {
            // Gaussian 03/09/16: Center, Atomic Number, Atomic Type, X, Y, Z
            [center, z, atype, x, y, zc]
                if center.parse::<usize>().is_ok() && atype.parse::<i32>().is_ok() =>
            {
                let z_num: i32 = z.parse().ok()?;
                Some((z_num, z, x, y, zc))
            }
            // Gaussian 98: Center, Atomic Number, X, Y, Z
            [center, z, x, y, zc] if center.parse::<usize>().is_ok() => {
                let z_num: i32 = z.parse().ok()?;
                Some((z_num, z, x, y, zc))
            }
            _ => None,
        }?;
        let (z_num, z_str, x, y, zc) = parsed;
        if z_num <= 0 { continue; } // Bỏ nguyên tử giả (X / Bq)
        atoms.push(atom(z_str, x, y, zc)?);
    }
    (!atoms.is_empty()).then_some((atoms, false))
}

fn parse_orca_block<R: BufRead>(reader: &mut R) -> Option<(Vec<Atom>, bool)> {
    let mut raw = Vec::new();
    let header = read_lossy_line(reader, &mut raw)?;
    if header.trim() != "CARTESIAN COORDINATES (ANGSTROEM)" {
        return None;
    }
    let sep = read_lossy_line(reader, &mut raw)?;
    if !is_dashes(&sep) { return None; }

    let mut atoms = vec![];
    while let Some(line) = read_lossy_line(reader, &mut raw) {
        let trimmed = line.trim();
        if trimmed.is_empty() || is_dashes(trimmed) {
            return (!atoms.is_empty()).then_some((atoms, true));
        }
        let w = words(trimmed);
        if let [sym, x, y, z] = w[..] {
            if sym.as_bytes().first().is_some_and(|b| b.is_ascii_alphabetic()) {
                if sym.eq_ignore_ascii_case("DA") { continue; } // Bỏ nguyên tử giả (DA)
                if let Some(a) = atom(sym, x, y, z) {
                    atoms.push(a);
                    continue;
                }
            }
        }
        return (!atoms.is_empty()).then_some((atoms, true));
    }
    (!atoms.is_empty()).then_some((atoms, false))
}

#[cfg(test)]
mod tests {
    use crate::io::formats::qm_output as formats;

    #[test]
    fn gaussian_output_reads_last_coordinates_backward_across_chunks() {
        let mut log = String::new();
        // Bước tối ưu hóa 1 (cũ - không được chọn)
        log.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0        9.999999    0.000000    0.000000\n\
      2          8           0        8.888888    0.000000    0.000000\n\
 ---------------------------------------------------------------------\n",
        );
        // Phần đệm lớn ở giữa
        for _ in 0..40 { log.push_str(" SCF Done:  E(RB3LYP) =  -113.30000000     A.U. after 10 cycles\n"); }
        // Bước tối ưu hóa cuối (phải được trích xuất)
        log.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0       -0.600000    0.100000    0.200000\n\
      2          8           0        0.600000   -0.100000   -0.200000\n\
      3          1           0       -1.100000    0.900000    0.000000\n\
 ---------------------------------------------------------------------\n",
        );
        // Phần tần số / thông tin cuối file dài hơn kích thước chunk nhỏ
        for _ in 0..30 { log.push_str(" Frequencies --   1500.0000   1600.0000   3100.0000\n"); }
        log.push_str(" Normal termination of Gaussian 16.\n");

        // Kiểm tra với nhiều kích thước chunk nhỏ (kể cả khi tiêu đề/bảng bị cắt ngang ranh giới chunk)
        for chunk in [64usize, 113, 256, 64 * 1024] {
            let mut cur = std::io::Cursor::new(log.as_bytes());
            let formats::Structure { atoms, bonds, .. } = formats::parse_output_reader(&mut cur, log.len() as u64, chunk).unwrap();
            assert!(bonds.is_empty());
            assert_eq!(atoms.len(), 3);
            assert_eq!(atoms[0].s, "C");
            assert_eq!(atoms[1].s, "O");
            assert_eq!(atoms[2].s, "H");
            assert!((atoms[0].p[0] - (-0.6)).abs() < 1e-4);
            assert!((atoms[1].p[0] - 0.6).abs() < 1e-4);
        }

        // Trường hợp bảng cuối bị cắt dở do job dừng giữa chừng: lùi về bảng hoàn chỉnh trước đó
        let mut crashed = log.clone();
        crashed.push_str(
            "                         Standard orientation:\n\
 ---------------------------------------------------------------------\n\
 Center     Atomic      Atomic             Coordinates (Angstroms)\n\
 Number     Number       Type             X           Y           Z\n\
 ---------------------------------------------------------------------\n\
      1          6           0        5.555555    0.000000    0.000000\n",
        );
        let mut cur = std::io::Cursor::new(crashed.as_bytes());
        let formats::Structure { atoms, .. } = formats::parse_output_reader(&mut cur, crashed.len() as u64, 128).unwrap();
        assert_eq!(atoms.len(), 3);
        assert!((atoms[0].p[0] - (-0.6)).abs() < 1e-4);
    }

    #[test]
    fn orca_output_reads_last_coordinates_backward_across_chunks() {
        let mut out = String::new();
        out.push_str(
            "---------------------------------\n\
CARTESIAN COORDINATES (ANGSTROEM)\n\
---------------------------------\n\
  C     9.000000    0.000000    0.000000\n\
  H     9.900000    0.000000    0.000000\n\
\n\
----------------------------\n\
CARTESIAN COORDINATES (A.U.)\n\
----------------------------\n",
        );
        for _ in 0..30 { out.push_str("  ITERATION    1   -78.123456789\n"); }
        out.push_str(
            "---------------------------------\n\
CARTESIAN COORDINATES (ANGSTROEM)\n\
---------------------------------\n\
  N     -0.550000    0.000000    0.000000\n\
  N      0.550000    0.000000    0.000000\n\
  H     -1.050000    0.850000    0.000000\n\
  H      1.050000   -0.850000    0.000000\n\
\n\
----------------------------\n\
CARTESIAN COORDINATES (A.U.)\n\
----------------------------\n\
  0 N     7.0000   0   14.007  -1.039349   0.000000   0.000000\n",
        );
        for _ in 0..25 { out.push_str("                         ****ORCA TERMINATED NORMALLY****\n"); }

        for chunk in [64usize, 97, 256, 64 * 1024] {
            let mut cur = std::io::Cursor::new(out.as_bytes());
            let formats::Structure { atoms, bonds, .. } = formats::parse_output_reader(&mut cur, out.len() as u64, chunk).unwrap();
            assert!(bonds.is_empty());
            assert_eq!(atoms.len(), 4);
            assert_eq!(atoms[0].s, "N");
            assert_eq!(atoms[1].s, "N");
            assert_eq!(atoms[2].s, "H");
            assert_eq!(atoms[3].s, "H");
            assert!((atoms[0].p[0] - (-0.55)).abs() < 1e-4);
            assert!((atoms[3].p[1] - (-0.85)).abs() < 1e-4);
        }
    }

}
