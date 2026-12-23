//! Pure-Rust streaming parser for binary DCD trajectory files (CP2K, NAMD, CHARMM, LAMMPS).
//! Computes O(1) byte offsets from the header and file length so RAM usage stays O(N) regardless
//! of frame count.

use std::io::{Read, Seek, SeekFrom};

#[derive(Clone, Debug)]
pub struct DcdHeader {
    pub natom: usize,
    pub nfree: usize,
    pub n_frames: usize,
    pub nset_header: i32,
    pub istart: i32,
    pub nsavc: i32,
    pub delta: f64,
    pub has_cell: bool,
    pub big_endian: bool,
    pub marker64: bool,
    pub header_end: u64,
    pub first_frame_size: u64,
    pub frame_size: u64,
    pub free_idx: Vec<u32>,
    pub title: String,
}

impl DcdHeader {
    pub fn frame_offset(&self, idx: usize) -> Option<u64> {
        if idx >= self.n_frames {
            return None;
        }
        if idx == 0 {
            return Some(self.header_end);
        }
        let step_off = ((idx - 1) as u64).checked_mul(self.frame_size)?;
        self.header_end
            .checked_add(self.first_frame_size)?
            .checked_add(step_off)
    }

    pub fn nset_mismatch(&self) -> bool {
        self.nset_header > 0 && self.nset_header as usize != self.n_frames
    }
}

pub struct DcdReader<R: Read + Seek> {
    src: R,
    pub hdr: DcdHeader,
    /// Reused raw byte buffer for one coordinate axis (4 * natom bytes)
    buf: Vec<u8>,
    /// Frame-0 reference coordinates when fixed atoms (NAMNF > 0) are present
    fixed_ref: Vec<[f32; 3]>,
}

impl<R: Read + Seek> DcdReader<R> {
    pub fn open(mut src: R, file_len: u64) -> Result<Self, String> {
        if file_len < 92 {
            return Err("Not a valid DCD file (file too small)".into());
        }
        src.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Failed to seek DCD file: {e}"))?;

        let mut head8 = [0u8; 8];
        src.read_exact(&mut head8)
            .map_err(|e| format!("Failed to read DCD header: {e}"))?;

        let le32 = i32::from_le_bytes([head8[0], head8[1], head8[2], head8[3]]);
        let be32 = i32::from_be_bytes([head8[0], head8[1], head8[2], head8[3]]);
        let le64 = i64::from_le_bytes(head8);
        let be64 = i64::from_be_bytes(head8);

        let (big_endian, marker64) = if le64 == 84 {
            (false, true)
        } else if be64 == 84 {
            (true, true)
        } else if le32 == 84 {
            (false, false)
        } else if be32 == 84 {
            (true, false)
        } else {
            return Err("Not a valid DCD file (unexpected header record size)".into());
        };

        let marker_len: u64 = if marker64 { 8 } else { 4 };
        // Position right after the opening record marker of Header Block 1
        src.seek(SeekFrom::Start(marker_len))
            .map_err(|e| format!("Failed to seek DCD header: {e}"))?;

        // Header Block 1: 84 bytes ("CORD" + 20 x i32 ICNTRL)
        let mut h1 = [0u8; 84];
        src.read_exact(&mut h1)
            .map_err(|e| format!("Failed to read DCD header block: {e}"))?;
        if &h1[0..4] != b"CORD" {
            return Err("Not a valid DCD file (missing CORD signature)".into());
        }
        let end1 = read_marker(&mut src, big_endian, marker64)?;
        if end1 != 84 {
            return Err("Corrupt DCD file (header block end marker mismatch)".into());
        }

        let mut icntrl = [0i32; 20];
        for (k, slot) in icntrl.iter_mut().enumerate() {
            let off = 4 + k * 4;
            *slot = read_i32(&h1[off..off + 4], big_endian);
        }

        let nset_header = icntrl[0];
        let istart = icntrl[1];
        let nsavc = if icntrl[2] > 0 { icntrl[2] } else { 1 };
        let namnf = icntrl[8];
        if namnf < 0 {
            return Err("Corrupt DCD file (negative fixed-atom count)".into());
        }
        let charmm = icntrl[19] != 0;
        let (delta, has_cell, has_4d) = if charmm {
            let d = f32::from_bits(icntrl[9] as u32) as f64;
            (d, icntrl[10] != 0, icntrl[11] != 0)
        } else {
            // Classic X-PLOR stores DELTA as f64 across icntrl[9..11]
            let d = read_f64(&h1[40..48], big_endian);
            (d, false, false)
        };
        let delta = if delta.is_finite() && delta >= 0.0 { delta } else { 0.0 };

        // Header Block 2: Title record (i32 NTITLE + NTITLE * 80 bytes)
        let title_len = read_marker(&mut src, big_endian, marker64)?;
        if title_len < 4 || title_len > 1024 * 1024 {
            return Err("Corrupt DCD file (invalid title block size)".into());
        }
        let mut title_raw = vec![0u8; title_len as usize];
        src.read_exact(&mut title_raw)
            .map_err(|e| format!("Failed to read DCD title block: {e}"))?;
        let title_end = read_marker(&mut src, big_endian, marker64)?;
        if title_end != title_len {
            return Err("Corrupt DCD file (title block end marker mismatch)".into());
        }
        let ntitle = read_i32(&title_raw[0..4], big_endian).max(0) as usize;
        let mut title_lines = Vec::new();
        for i in 0..ntitle {
            let start = 4 + i * 80;
            let end = start + 80;
            if end > title_raw.len() {
                break;
            }
            let s = String::from_utf8_lossy(&title_raw[start..end]);
            let trimmed = s.trim_matches(|c: char| c == '\0' || c.is_whitespace());
            if !trimmed.is_empty() {
                title_lines.push(trimmed.to_string());
            }
        }
        let title = title_lines.join(" | ");

        // Header Block 3: NATOM record (4 bytes)
        let natom_m1 = read_marker(&mut src, big_endian, marker64)?;
        if natom_m1 != 4 {
            return Err("Corrupt DCD file (invalid NATOM record size)".into());
        }
        let mut natom_raw = [0u8; 4];
        src.read_exact(&mut natom_raw)
            .map_err(|e| format!("Failed to read DCD NATOM: {e}"))?;
        let natom_i32 = read_i32(&natom_raw, big_endian);
        let natom_m2 = read_marker(&mut src, big_endian, marker64)?;
        if natom_m2 != 4 {
            return Err("Corrupt DCD file (NATOM end marker mismatch)".into());
        }
        if natom_i32 <= 0 {
            return Err("Corrupt DCD file (NATOM must be positive)".into());
        }
        let natom = natom_i32 as usize;
        let namnf_usize = namnf as usize;
        if namnf_usize > natom {
            return Err("Corrupt DCD file (fixed-atom count exceeds NATOM)".into());
        }
        let nfree = natom - namnf_usize;

        // Validate frame sizes against file_len BEFORE allocating any per-atom buffers
        let rec_size = |payload: u64| -> Result<u64, String> {
            payload
                .checked_add(marker_len * 2)
                .ok_or_else(|| "Corrupt DCD file (record size overflow)".to_string())
        };
        let coord_axes: u64 = if has_4d { 4 } else { 3 };
        let cell_rec = if has_cell { rec_size(48)? } else { 0 };
        let frame_bytes = |k: usize| -> Result<u64, String> {
            let payload = (k as u64)
                .checked_mul(4)
                .ok_or_else(|| "Corrupt DCD file (coordinate size overflow)".to_string())?;
            let one_axis = rec_size(payload)?;
            let axes_total = one_axis
                .checked_mul(coord_axes)
                .ok_or_else(|| "Corrupt DCD file (frame size overflow)".to_string())?;
            cell_rec
                .checked_add(axes_total)
                .ok_or_else(|| "Corrupt DCD file (frame size overflow)".to_string())
        };
        let first_frame_size = frame_bytes(natom)?;
        let frame_size = frame_bytes(nfree)?;
        let free_rec_bytes = if namnf_usize > 0 {
            let payload = (nfree as u64)
                .checked_mul(4)
                .ok_or_else(|| "Corrupt DCD file (free-atom list overflow)".to_string())?;
            rec_size(payload)?
        } else {
            0
        };

        let pos_before_free = src
            .stream_position()
            .map_err(|e| format!("Failed to get DCD stream position: {e}"))?;
        let header_end = pos_before_free
            .checked_add(free_rec_bytes)
            .ok_or_else(|| "Corrupt DCD file (header size overflow)".to_string())?;
        let min_file_len = header_end
            .checked_add(first_frame_size)
            .ok_or_else(|| "Corrupt DCD file (file size overflow)".to_string())?;
        if file_len < min_file_len {
            return Err("Corrupt or truncated DCD file (no complete frames found)".into());
        }

        // Optional Block 4: Free-atom indices (1-based) if NAMNF > 0
        let mut free_idx = Vec::new();
        if namnf_usize > 0 {
            let expected = (nfree as u64) * 4;
            let fm1 = read_marker(&mut src, big_endian, marker64)?;
            if fm1 != expected {
                return Err("Corrupt DCD file (free-atom record size mismatch)".into());
            }
            let mut fbuf = vec![0u8; expected as usize];
            src.read_exact(&mut fbuf)
                .map_err(|e| format!("Failed to read DCD free-atom indices: {e}"))?;
            let fm2 = read_marker(&mut src, big_endian, marker64)?;
            if fm2 != expected {
                return Err("Corrupt DCD file (free-atom end marker mismatch)".into());
            }
            free_idx.reserve_exact(nfree);
            for chunk in fbuf.chunks_exact(4) {
                let idx1 = read_i32(chunk, big_endian);
                if idx1 < 1 || (idx1 as usize) > natom {
                    return Err("Corrupt DCD file (free-atom index out of range)".into());
                }
                free_idx.push((idx1 - 1) as u32);
            }
        }

        let rem = file_len - min_file_len;
        let extra_frames = if frame_size > 0 { rem / frame_size } else { 0 };
        let n_frames_u64 = 1u64
            .checked_add(extra_frames)
            .ok_or_else(|| "Corrupt DCD file (frame count overflow)".to_string())?;
        let n_frames = usize::try_from(n_frames_u64)
            .map_err(|_| "DCD frame count exceeds platform limit".to_string())?;

        let hdr = DcdHeader {
            natom,
            nfree,
            n_frames,
            nset_header,
            istart,
            nsavc,
            delta,
            has_cell,
            big_endian,
            marker64,
            header_end,
            first_frame_size,
            frame_size,
            free_idx,
            title,
        };

        let mut reader = Self {
            src,
            hdr,
            buf: vec![0u8; natom * 4],
            fixed_ref: Vec::new(),
        };

        if namnf_usize > 0 {
            let mut ref_coords = vec![[0.0f32; 3]; natom];
            reader.read_frame(0, &mut ref_coords)?;
            reader.fixed_ref = ref_coords;
        }

        Ok(reader)
    }

    /// Reads frame `idx` into `out` (length must equal `hdr.natom`).
    /// Returns the decoded unit cell `[a, b, c, alpha, beta, gamma]` in Å / degrees if present.
    pub fn read_frame(
        &mut self,
        idx: usize,
        out: &mut [[f32; 3]],
    ) -> Result<Option<[f64; 6]>, String> {
        if out.len() != self.hdr.natom {
            return Err(format!(
                "Frame buffer length mismatch: expected {}, got {}",
                self.hdr.natom,
                out.len()
            ));
        }
        let offset = self
            .hdr
            .frame_offset(idx)
            .ok_or_else(|| format!("DCD frame index {idx} out of range (0..{})", self.hdr.n_frames))?;

        self.src
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek to DCD frame {idx}: {e}"))?;

        let be = self.hdr.big_endian;
        let m64 = self.hdr.marker64;

        let cell = if self.hdr.has_cell {
            let cm1 = read_marker(&mut self.src, be, m64)?;
            if cm1 != 48 {
                return Err(format!("Corrupt DCD frame {idx} (unit cell marker {cm1} != 48)"));
            }
            let mut craw = [0u8; 48];
            self.src
                .read_exact(&mut craw)
                .map_err(|e| format!("Failed to read DCD unit cell at frame {idx}: {e}"))?;
            let cm2 = read_marker(&mut self.src, be, m64)?;
            if cm2 != 48 {
                return Err(format!("Corrupt DCD frame {idx} (unit cell end marker mismatch)"));
            }
            let vals = [
                read_f64(&craw[0..8], be),
                read_f64(&craw[8..16], be),
                read_f64(&craw[16..24], be),
                read_f64(&craw[24..32], be),
                read_f64(&craw[32..40], be),
                read_f64(&craw[40..48], be),
            ];
            decode_dcd_cell(vals)
        } else {
            None
        };

        let use_fixed = idx > 0 && !self.hdr.free_idx.is_empty();
        if use_fixed {
            out.copy_from_slice(&self.fixed_ref);
        }
        let count = if use_fixed { self.hdr.nfree } else { self.hdr.natom };
        let byte_len = count * 4;
        let expected_m = byte_len as u64;

        for axis in 0..3 {
            let m1 = read_marker(&mut self.src, be, m64)?;
            if m1 != expected_m {
                return Err(format!(
                    "Corrupt DCD frame {idx} (axis {axis} marker {m1} != {expected_m})"
                ));
            }
            self.src
                .read_exact(&mut self.buf[..byte_len])
                .map_err(|e| format!("Failed to read DCD coordinates at frame {idx}: {e}"))?;
            let m2 = read_marker(&mut self.src, be, m64)?;
            if m2 != expected_m {
                return Err(format!(
                    "Corrupt DCD frame {idx} (axis {axis} end marker mismatch)"
                ));
            }
            if use_fixed {
                for (j, chunk) in self.buf[..byte_len].chunks_exact(4).enumerate() {
                    let v = read_f32(chunk, be);
                    out[self.hdr.free_idx[j] as usize][axis] = v;
                }
            } else {
                for (k, chunk) in self.buf[..byte_len].chunks_exact(4).enumerate() {
                    out[k][axis] = read_f32(chunk, be);
                }
            }
        }

        Ok(cell)
    }
}

/// Decodes DCD unit cell `[A, gamma, B, beta, alpha, C]` (angles in degrees or cosines)
/// into standard `[a, b, c, alpha, beta, gamma]` in Å and degrees.
pub fn decode_dcd_cell(raw: [f64; 6]) -> Option<[f64; 6]> {
    if !raw.iter().all(|v| v.is_finite()) {
        return None;
    }
    let (a, b, c) = (raw[0], raw[2], raw[5]);
    if a <= 0.0 || b <= 0.0 || c <= 0.0 {
        return None;
    }
    let (g_raw, b_raw, a_raw) = (raw[1], raw[3], raw[4]);
    let is_cosine = g_raw.abs() <= 1.0 && b_raw.abs() <= 1.0 && a_raw.abs() <= 1.0;
    let to_deg = |v: f64| {
        if is_cosine {
            v.clamp(-1.0, 1.0).acos().to_degrees()
        } else {
            v
        }
    };
    let (alpha, beta, gamma) = (to_deg(a_raw), to_deg(b_raw), to_deg(g_raw));
    if alpha <= 0.0 || alpha >= 180.0 || beta <= 0.0 || beta >= 180.0 || gamma <= 0.0 || gamma >= 180.0 {
        return None;
    }
    Some([a, b, c, alpha, beta, gamma])
}

fn read_marker<R: Read>(src: &mut R, big_endian: bool, marker64: bool) -> Result<u64, String> {
    if marker64 {
        let mut b = [0u8; 8];
        src.read_exact(&mut b)
            .map_err(|e| format!("Unexpected EOF reading DCD 64-bit record marker: {e}"))?;
        let v = if big_endian { i64::from_be_bytes(b) } else { i64::from_le_bytes(b) };
        if v < 0 {
            return Err("Corrupt DCD file (negative 64-bit record marker)".into());
        }
        Ok(v as u64)
    } else {
        let mut b = [0u8; 4];
        src.read_exact(&mut b)
            .map_err(|e| format!("Unexpected EOF reading DCD record marker: {e}"))?;
        let v = if big_endian { i32::from_be_bytes(b) } else { i32::from_le_bytes(b) };
        if v < 0 {
            return Err("Corrupt DCD file (negative record marker)".into());
        }
        Ok(v as u64)
    }
}

#[inline]
fn read_i32(b: &[u8], big_endian: bool) -> i32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if big_endian { i32::from_be_bytes(arr) } else { i32::from_le_bytes(arr) }
}

#[inline]
fn read_f32(b: &[u8], big_endian: bool) -> f32 {
    let arr = [b[0], b[1], b[2], b[3]];
    if big_endian { f32::from_be_bytes(arr) } else { f32::from_le_bytes(arr) }
}

#[inline]
fn read_f64(b: &[u8], big_endian: bool) -> f64 {
    let arr = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    if big_endian { f64::from_be_bytes(arr) } else { f64::from_le_bytes(arr) }
}

#[cfg(test)]
pub(crate) mod tests {
    use crate::io::dcd;

    fn write_dcd_rec(out: &mut Vec<u8>, payload: &[u8], be: bool, m64: bool) {
        let len = payload.len();
        if m64 {
            let b = if be { (len as i64).to_be_bytes() } else { (len as i64).to_le_bytes() };
            out.extend_from_slice(&b);
            out.extend_from_slice(payload);
            out.extend_from_slice(&b);
        } else {
            let b = if be { (len as i32).to_be_bytes() } else { (len as i32).to_le_bytes() };
            out.extend_from_slice(&b);
            out.extend_from_slice(payload);
            out.extend_from_slice(&b);
        }
    }

    fn push_i32(v: &mut Vec<u8>, x: i32, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }

    fn push_f32(v: &mut Vec<u8>, x: f32, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }

    fn push_f64(v: &mut Vec<u8>, x: f64, be: bool) {
        v.extend_from_slice(&if be { x.to_be_bytes() } else { x.to_le_bytes() });
    }

    pub(crate) fn build_synthetic_dcd(
        frames: &[Vec<[f32; 3]>],
        cells: Option<&[[f64; 6]]>,
        be: bool,
        m64: bool,
        has_4d: bool,
        nset_override: Option<i32>,
        fixed_indices_0based: &[usize],
    ) -> Vec<u8> {
        let natom = frames[0].len();
        let free_idx: Vec<usize> = (0..natom).filter(|i| !fixed_indices_0based.contains(i)).collect();
        let namnf = fixed_indices_0based.len() as i32;

        let mut out = Vec::new();
        let mut h1 = Vec::with_capacity(84);
        h1.extend_from_slice(b"CORD");
        let mut icntrl = [0i32; 20];
        icntrl[0] = nset_override.unwrap_or(frames.len() as i32);
        icntrl[1] = 0;
        icntrl[2] = 5;
        icntrl[8] = namnf;
        icntrl[9] = 1.0f32.to_bits() as i32;
        icntrl[10] = if cells.is_some() { 1 } else { 0 };
        icntrl[11] = if has_4d { 1 } else { 0 };
        icntrl[19] = 24;
        for v in icntrl { push_i32(&mut h1, v, be); }
        write_dcd_rec(&mut out, &h1, be, m64);

        let mut h2 = Vec::new();
        push_i32(&mut h2, 1, be);
        let mut line = [b' '; 80];
        let msg = b"REMARK synthetic test DCD";
        line[..msg.len()].copy_from_slice(msg);
        h2.extend_from_slice(&line);
        write_dcd_rec(&mut out, &h2, be, m64);

        let mut h3 = Vec::new();
        push_i32(&mut h3, natom as i32, be);
        write_dcd_rec(&mut out, &h3, be, m64);

        if namnf > 0 {
            let mut h4 = Vec::new();
            for &fi in &free_idx {
                push_i32(&mut h4, (fi + 1) as i32, be);
            }
            write_dcd_rec(&mut out, &h4, be, m64);
        }

        for (fi, coords) in frames.iter().enumerate() {
            if let Some(cs) = cells {
                let mut cb = Vec::with_capacity(48);
                for &v in &cs[fi] { push_f64(&mut cb, v, be); }
                write_dcd_rec(&mut out, &cb, be, m64);
            }
            let indices: Vec<usize> = if fi == 0 || namnf == 0 {
                (0..natom).collect()
            } else {
                free_idx.clone()
            };
            for axis in 0..3 {
                let mut ab = Vec::with_capacity(indices.len() * 4);
                for &k in &indices { push_f32(&mut ab, coords[k][axis], be); }
                write_dcd_rec(&mut out, &ab, be, m64);
            }
            if has_4d {
                let mut d4 = Vec::with_capacity(indices.len() * 4);
                for _ in &indices { push_f32(&mut d4, 0.0, be); }
                write_dcd_rec(&mut out, &d4, be, m64);
            }
        }
        out
    }

    #[test]
    fn dcd_reader_variants_fixed_atoms_errors_and_bounded_memory() {
        let frames = vec![
            vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]],
            vec![[1.0, 2.0, 3.0], [4.5, 5.5, 6.5], [7.5, 8.5, 9.5]],
            vec![[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [8.0, 9.0, 10.0]],
        ];
        let cells_deg = [
            [10.0, 90.0, 11.0, 90.0, 90.0, 12.0],
            [10.5, 90.0, 11.5, 90.0, 90.0, 12.5],
            [11.0, 90.0, 12.0, 90.0, 90.0, 13.0],
        ];
        let cells_cos = [
            [10.0, 0.0, 11.0, 0.0, 0.0, 12.0],
            [10.5, 0.5, 11.5, 0.0, 0.0, 12.5],
            [11.0, 0.0, 12.0, 0.0, 0.0, 13.0],
        ];

        for (be, m64, has_4d, use_cos) in [
            (false, false, false, false),
            (true, false, false, false),
            (false, true, true, true),
        ] {
            let cells = if use_cos { &cells_cos[..] } else { &cells_deg[..] };
            let mut bytes = build_synthetic_dcd(&frames, Some(cells), be, m64, has_4d, Some(0), &[]);
            bytes.extend_from_slice(&[0u8; 25]); // truncated tail frame ignored cleanly
            let flen = bytes.len() as u64;
            let mut reader = dcd::DcdReader::open(std::io::Cursor::new(bytes), flen).unwrap();
            assert_eq!(reader.hdr.natom, 3);
            assert_eq!(reader.hdr.n_frames, 3);
            assert!(!reader.hdr.nset_mismatch());
            let mut out = vec![[0.0f32; 3]; 3];
            for idx in [2, 0, 1] {
                let cell = reader.read_frame(idx, &mut out).unwrap().unwrap();
                assert_eq!(out, frames[idx]);
                assert!((cell[0] - cells[idx][0]).abs() < 1e-6);
                assert!((cell[1] - cells[idx][2]).abs() < 1e-6);
                assert!((cell[2] - cells[idx][5]).abs() < 1e-6);
                if use_cos && idx == 1 {
                    assert!((cell[5] - 60.0).abs() < 1e-5);
                } else {
                    assert!((cell[5] - 90.0).abs() < 1e-5);
                }
            }
        }

        // Fixed atoms (NAMNF = 1, atom 0 fixed) + NSET mismatch detection
        let fixed_bytes = build_synthetic_dcd(&frames, None, false, false, false, Some(99), &[0]);
        let flen = fixed_bytes.len() as u64;
        let mut reader = dcd::DcdReader::open(std::io::Cursor::new(fixed_bytes), flen).unwrap();
        assert_eq!(reader.hdr.nfree, 2);
        assert!(reader.hdr.nset_mismatch());
        let mut out = vec![[0.0f32; 3]; 3];
        reader.read_frame(2, &mut out).unwrap();
        assert_eq!(out[0], [1.0, 2.0, 3.0]);
        assert_eq!(out[1], [5.0, 6.0, 7.0]);
        assert_eq!(out[2], [8.0, 9.0, 10.0]);

        // Corrupt / huge NATOM inputs return Err without panicking or allocating
        assert!(dcd::DcdReader::open(std::io::Cursor::new(b"not a dcd file".to_vec()), 14).is_err());
        let mut bad_natom = build_synthetic_dcd(&frames, None, false, false, false, None, &[]);
        let pos_natom = 92 + 8 + 84 + 4;
        bad_natom[pos_natom..pos_natom + 4].copy_from_slice(&500_000_000i32.to_le_bytes());
        let flen = bad_natom.len() as u64;
        assert!(dcd::DcdReader::open(std::io::Cursor::new(bad_natom), flen).is_err());

        // Bounded memory: virtual Read+Seek stub representing 200,000 frames
        struct VirtualDcd {
            header: Vec<u8>,
            frame: Vec<u8>,
            n_frames: u64,
            pos: u64,
        }
        impl std::io::Read for VirtualDcd {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                let total = self.header.len() as u64 + self.n_frames * self.frame.len() as u64;
                if self.pos >= total { return Ok(0); }
                let hlen = self.header.len() as u64;
                let flen = self.frame.len() as u64;
                let mut written = 0usize;
                while written < buf.len() && self.pos < total {
                    if self.pos < hlen {
                        let avail = (hlen - self.pos) as usize;
                        let take = avail.min(buf.len() - written);
                        buf[written..written + take]
                            .copy_from_slice(&self.header[self.pos as usize..self.pos as usize + take]);
                        self.pos += take as u64;
                        written += take;
                    } else {
                        let foff = ((self.pos - hlen) % flen) as usize;
                        let avail = self.frame.len() - foff;
                        let take = avail.min(buf.len() - written);
                        buf[written..written + take].copy_from_slice(&self.frame[foff..foff + take]);
                        self.pos += take as u64;
                        written += take;
                    }
                }
                Ok(written)
            }
        }
        impl std::io::Seek for VirtualDcd {
            fn seek(&mut self, pos: std::io::SeekFrom) -> std::io::Result<u64> {
                let total = self.header.len() as u64 + self.n_frames * self.frame.len() as u64;
                let next = match pos {
                    std::io::SeekFrom::Start(s) => s as i64,
                    std::io::SeekFrom::End(e) => total as i64 + e,
                    std::io::SeekFrom::Current(c) => self.pos as i64 + c,
                };
                self.pos = next.max(0) as u64;
                Ok(self.pos)
            }
        }
        let one_frame_dcd = build_synthetic_dcd(&frames[..1], None, false, false, false, Some(200_000), &[]);
        let header_end = 92 + (8 + 84) + 12;
        let v_header = one_frame_dcd[..header_end].to_vec();
        let v_frame = one_frame_dcd[header_end..].to_vec();
        let v_total = v_header.len() as u64 + 200_000 * v_frame.len() as u64;
        let vsrc = VirtualDcd { header: v_header, frame: v_frame, n_frames: 200_000, pos: 0 };
        let mut vreader = dcd::DcdReader::open(vsrc, v_total).unwrap();
        assert_eq!(vreader.hdr.n_frames, 200_000);
        let mut vout = vec![[0.0f32; 3]; 3];
        vreader.read_frame(199_999, &mut vout).unwrap();
        assert_eq!(vout, frames[0]);
    }

}
