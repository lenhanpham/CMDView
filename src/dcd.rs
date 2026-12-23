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
