//! Pure-Rust streaming reader for binary XTC trajectory files (XDR framing + 3D coordinate codec).
//! Supports both 32-bit (magic 1995) and 64-bit (magic 2023) compressed frame sizes, indexes frames
//! at 8 B/frame without decompressing coordinates, and reuses a single scratch buffer in RAM.

use crate::io::cell::cell_from_vectors;
use std::io::{BufReader, Read, Seek, SeekFrom};

const XTC_MAGIC_1995: i32 = 1995;
const XTC_MAGIC_2023: i32 = 2023;
const FIRSTIDX: usize = 9;

const MAGICINTS: [u32; 73] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0,
    8, 10, 12, 16, 20, 25, 32, 40, 50, 64,
    80, 101, 128, 161, 203, 256, 322, 406, 512, 645,
    812, 1024, 1290, 1625, 2048, 2580, 3250, 4096, 5060, 6501,
    8192, 10321, 13003, 16384, 20642, 26007, 32768, 41285, 52015, 65536,
    82570, 104031, 131072, 165140, 208063, 262144, 330280, 416127, 524287, 660561,
    832255, 1048576, 1321122, 1664510, 2097152, 2642245, 3329021, 4194304, 5284491, 6658042,
    8388607, 10568983, 13316085, 16777216,
];

#[derive(Clone, Debug)]
pub struct XtcHeader {
    pub natom: usize,
    pub n_frames: usize,
    pub time_start_ps: f32,
    pub time_end_ps: f32,
    pub precision: f32,
    pub truncated_note: Option<String>,
}

#[derive(Clone, Debug)]
pub struct XtcFrameMeta {
    pub step: i32,
    pub time_ps: f32,
    pub cell: Option<[f64; 6]>,
}

pub struct XtcReader<R: Read + Seek> {
    src: R,
    pub hdr: XtcHeader,
    pub(crate) offsets: Vec<u64>,
    raw_buf: Vec<u8>,
}

impl<R: Read + Seek> XtcReader<R> {
    /// Scans frame headers to build an 8 B/frame byte-offset index without decompressing coordinates.
    pub fn open(mut src: R, file_len: u64) -> Result<Self, String> {
        if file_len < 60 {
            return Err("Not a valid XTC file (file too small)".into());
        }
        src.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Failed to seek XTC file: {e}"))?;

        // Buffer sequential header scans (256 KB) so small/medium frames index with ~0 seeks
        let mut reader = BufReader::with_capacity(256 * 1024, src);
        let mut offsets = Vec::new();
        let mut pos = 0u64;
        let mut natom = 0usize;
        let mut time_start_ps = 0.0f32;
        let mut time_end_ps = 0.0f32;
        let mut precision = 0.0f32;
        let mut truncated_note = None;

        while pos < file_len {
            let remaining = file_len - pos;
            if remaining < 56 {
                if !offsets.is_empty() {
                    truncated_note = Some(format!(
                        "Stopped XTC indexing after {} frames (truncated trailing frame)",
                        offsets.len()
                    ));
                }
                break;
            }
            let mut h56 = [0u8; 56];
            if reader.read_exact(&mut h56).is_err() {
                break;
            }
            let magic = read_be_i32(&h56[0..4]);
            if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
                if offsets.is_empty() {
                    return Err("Not a valid XTC file (unexpected magic header)".into());
                }
                truncated_note = Some(format!(
                    "Stopped XTC indexing at frame {} (invalid frame header)",
                    offsets.len() + 1
                ));
                break;
            }
            let frame_natom_i32 = read_be_i32(&h56[4..8]);
            let time_ps = read_be_f32(&h56[12..16]);
            let lsize = read_be_i32(&h56[52..56]);
            if frame_natom_i32 <= 0 || lsize != frame_natom_i32 {
                if offsets.is_empty() {
                    return Err("Corrupt XTC file (invalid atom count in header)".into());
                }
                truncated_note = Some(format!(
                    "Stopped XTC indexing at frame {} (corrupt atom count)",
                    offsets.len() + 1
                ));
                break;
            }
            let frame_natom = frame_natom_i32 as usize;
            if offsets.is_empty() {
                natom = frame_natom;
                time_start_ps = if time_ps.is_finite() { time_ps } else { 0.0 };
            } else if frame_natom != natom {
                truncated_note = Some(format!(
                    "Stopped XTC indexing at frame {} (atom count {frame_natom} != {natom})",
                    offsets.len() + 1
                ));
                break;
            }

            let frame_total_bytes = if frame_natom <= 9 {
                let Some(coord_bytes) = (frame_natom as u64).checked_mul(12) else {
                    break;
                };
                let Some(total) = 56u64.checked_add(coord_bytes) else {
                    break;
                };
                if total > remaining {
                    if !offsets.is_empty() {
                        truncated_note = Some(format!(
                            "Stopped XTC indexing after {} frames (truncated frame payload)",
                            offsets.len()
                        ));
                    }
                    break;
                }
                let Ok(skip) = i64::try_from(coord_bytes) else {
                    break;
                };
                if reader.seek_relative(skip).is_err() {
                    break;
                }
                total
            } else {
                let len_field_size: u64 = if magic == XTC_MAGIC_2023 { 8 } else { 4 };
                let meta_size = 32 + len_field_size;
                if 56 + meta_size > remaining {
                    if !offsets.is_empty() {
                        truncated_note = Some(format!(
                            "Stopped XTC indexing after {} frames (truncated frame metadata)",
                            offsets.len()
                        ));
                    }
                    break;
                }
                let mut m40 = [0u8; 40];
                if reader.read_exact(&mut m40[..meta_size as usize]).is_err() {
                    break;
                }
                let prec = read_be_f32(&m40[0..4]);
                let smallidx = read_be_i32(&m40[28..32]);
                let nbytes_i64 = if magic == XTC_MAGIC_2023 {
                    read_be_i64(&m40[32..40])
                } else {
                    read_be_i32(&m40[32..36]) as i64
                };
                if !prec.is_finite()
                    || prec <= 0.0
                    || smallidx < 0
                    || (smallidx as usize) >= MAGICINTS.len()
                    || nbytes_i64 < 0
                {
                    if offsets.is_empty() {
                        return Err("Corrupt XTC file (invalid compression metadata)".into());
                    }
                    truncated_note = Some(format!(
                        "Stopped XTC indexing at frame {} (corrupt compression metadata)",
                        offsets.len() + 1
                    ));
                    break;
                }
                if offsets.is_empty() {
                    precision = prec;
                }
                let nbytes = nbytes_i64 as u64;
                let Some(padded) = nbytes.checked_add(3).map(|v| v & !3) else {
                    break;
                };
                let Some(total) = (56 + meta_size).checked_add(padded) else {
                    break;
                };
                if total > remaining {
                    if !offsets.is_empty() {
                        truncated_note = Some(format!(
                            "Stopped XTC indexing after {} frames (truncated compressed frame)",
                            offsets.len()
                        ));
                    }
                    break;
                }
                let Ok(skip) = i64::try_from(padded) else {
                    break;
                };
                if reader.seek_relative(skip).is_err() {
                    break;
                }
                total
            };

            offsets.push(pos);
            if time_ps.is_finite() {
                time_end_ps = time_ps;
            }
            pos += frame_total_bytes;
        }

        if offsets.is_empty() || natom == 0 {
            return Err("Corrupt or truncated XTC file (no complete frames found)".into());
        }

        let src = reader.into_inner();
        let n_frames = offsets.len();
        Ok(Self {
            src,
            hdr: XtcHeader {
                natom,
                n_frames,
                time_start_ps,
                time_end_ps,
                precision,
                truncated_note,
            },
            offsets,
            raw_buf: Vec::new(),
        })
    }

    /// Shrinks the internal byte-offset table to a 0-based inclusive slice `[s0..=e0]` with `interval`.
    pub fn slice_offsets(&mut self, s0: usize, e0: usize, interval: usize) {
        let interval = interval.max(1);
        let selected: Vec<u64> = (s0..=e0)
            .step_by(interval)
            .filter_map(|k| self.offsets.get(k).copied())
            .collect();
        self.offsets = selected;
        self.offsets.shrink_to_fit();
    }

    #[cfg(test)]
    pub fn index_bytes(&self) -> usize {
        self.offsets.len() * std::mem::size_of::<u64>()
    }

    /// Reads frame `idx` (index into `self.offsets`) into `out` in Ångströms (`× 10.0` from nm).
    pub fn read_frame(
        &mut self,
        idx: usize,
        out: &mut [[f32; 3]],
    ) -> Result<XtcFrameMeta, String> {
        if out.len() != self.hdr.natom {
            return Err(format!(
                "Frame buffer length mismatch: expected {}, got {}",
                self.hdr.natom,
                out.len()
            ));
        }
        let offset = *self
            .offsets
            .get(idx)
            .ok_or_else(|| format!("XTC frame index {idx} out of range (0..{})", self.offsets.len()))?;

        self.src
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek to XTC frame {idx}: {e}"))?;

        let mut h56 = [0u8; 56];
        self.src
            .read_exact(&mut h56)
            .map_err(|e| format!("Failed to read XTC header at frame {idx}: {e}"))?;

        let magic = read_be_i32(&h56[0..4]);
        if magic != XTC_MAGIC_1995 && magic != XTC_MAGIC_2023 {
            return Err(format!("Corrupt XTC frame {idx} (invalid magic {magic})"));
        }
        let natoms = read_be_i32(&h56[4..8]);
        let step = read_be_i32(&h56[8..12]);
        let time_ps = read_be_f32(&h56[12..16]);
        let lsize = read_be_i32(&h56[52..56]);
        if natoms <= 0 || natoms as usize != self.hdr.natom || lsize != natoms {
            return Err(format!("Corrupt XTC frame {idx} (atom count mismatch)"));
        }

        let mut b = [0.0f64; 9];
        for (k, slot) in b.iter_mut().enumerate() {
            *slot = read_be_f32(&h56[16 + k * 4..20 + k * 4]) as f64 * 10.0;
        }
        let cell = cell_from_vectors([b[0], b[1], b[2]], [b[3], b[4], b[5]], [b[6], b[7], b[8]]);

        let natoms_usize = natoms as usize;
        if natoms_usize <= 9 {
            let byte_len = natoms_usize * 12;
            self.raw_buf.resize(byte_len, 0);
            self.src
                .read_exact(&mut self.raw_buf[..byte_len])
                .map_err(|e| format!("Failed to read uncompressed XTC coordinates at frame {idx}: {e}"))?;
            for (k, slot) in out.iter_mut().enumerate() {
                let off = k * 12;
                *slot = [
                    read_be_f32(&self.raw_buf[off..off + 4]) * 10.0,
                    read_be_f32(&self.raw_buf[off + 4..off + 8]) * 10.0,
                    read_be_f32(&self.raw_buf[off + 8..off + 12]) * 10.0,
                ];
            }
            return Ok(XtcFrameMeta { step, time_ps, cell });
        }

        let len_field_size = if magic == XTC_MAGIC_2023 { 8 } else { 4 };
        let meta_size = 32 + len_field_size;
        let mut m40 = [0u8; 40];
        self.src
            .read_exact(&mut m40[..meta_size])
            .map_err(|e| format!("Failed to read XTC compression header at frame {idx}: {e}"))?;

        let precision = read_be_f32(&m40[0..4]);
        if !precision.is_finite() || precision <= 0.0 {
            return Err(format!("Corrupt XTC frame {idx} (invalid precision)"));
        }
        let minint = [
            read_be_i32(&m40[4..8]),
            read_be_i32(&m40[8..12]),
            read_be_i32(&m40[12..16]),
        ];
        let maxint = [
            read_be_i32(&m40[16..20]),
            read_be_i32(&m40[20..24]),
            read_be_i32(&m40[24..28]),
        ];
        let smallidx_i32 = read_be_i32(&m40[28..32]);
        if smallidx_i32 < 0 || (smallidx_i32 as usize) >= MAGICINTS.len() {
            return Err(format!("Corrupt XTC frame {idx} (smallidx out of range)"));
        }
        let nbytes_i64 = if magic == XTC_MAGIC_2023 {
            read_be_i64(&m40[32..40])
        } else {
            read_be_i32(&m40[32..36]) as i64
        };
        if nbytes_i64 < 0 {
            return Err(format!("Corrupt XTC frame {idx} (negative compressed size)"));
        }
        let nbytes = usize::try_from(nbytes_i64)
            .map_err(|_| format!("XTC frame {idx} compressed size exceeds platform limit"))?;
        self.raw_buf.resize(nbytes, 0);
        self.src
            .read_exact(&mut self.raw_buf[..nbytes])
            .map_err(|e| format!("Failed to read XTC compressed payload at frame {idx}: {e}"))?;

        decompress_coords(
            &self.raw_buf[..nbytes],
            precision,
            minint,
            maxint,
            smallidx_i32 as usize,
            out,
        )?;

        Ok(XtcFrameMeta { step, time_ps, cell })
    }
}

fn size_of_int(size: u32) -> u32 {
    32 - size.leading_zeros()
}

fn size_of_ints(sizes: [u32; 3]) -> u32 {
    let prod = (sizes[0] as u128) * (sizes[1] as u128) * (sizes[2] as u128);
    if prod == 0 {
        0
    } else {
        128 - prod.leading_zeros()
    }
}

struct BitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bits_avail: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, byte_pos: 0, bit_buf: 0, bits_avail: 0 }
    }

    #[inline]
    fn read_bits(&mut self, nbits: u32) -> Result<u32, String> {
        if nbits == 0 {
            return Ok(0);
        }
        debug_assert!(nbits <= 32);
        while self.bits_avail < nbits {
            let b = if self.byte_pos < self.data.len() {
                let v = self.data[self.byte_pos];
                self.byte_pos += 1;
                v
            } else {
                // Allow zero-padded trailing bits up to 4-byte XDR boundary, reject further overruns
                if self.byte_pos >= self.data.len() + 4 {
                    return Err("Corrupt XTC bitstream (unexpected end of compressed data)".into());
                }
                self.byte_pos += 1;
                0
            };
            self.bit_buf = (self.bit_buf << 8) | (b as u64);
            self.bits_avail += 8;
        }
        self.bits_avail -= nbits;
        let mask = if nbits == 32 { u64::from(u32::MAX) } else { (1u64 << nbits) - 1 };
        Ok(((self.bit_buf >> self.bits_avail) & mask) as u32)
    }

    #[inline]
    fn read_ints(&mut self, sizes: [u32; 3], mut num_of_bits: u32) -> Result<[u32; 3], String> {
        let s1 = sizes[1] as u128;
        let s2 = sizes[2] as u128;
        if s1 == 0 || s2 == 0 {
            return Err("Corrupt XTC bitstream (zero coordinate radix)".into());
        }
        let mut val: u128 = 0;
        let mut shift = 0u32;
        while num_of_bits > 8 {
            val |= (self.read_bits(8)? as u128) << shift;
            shift += 8;
            num_of_bits -= 8;
        }
        if num_of_bits > 0 {
            val |= (self.read_bits(num_of_bits)? as u128) << shift;
        }
        let z = (val % s2) as u32;
        val /= s2;
        let y = (val % s1) as u32;
        val /= s1;
        let x = val as u32;
        Ok([x, y, z])
    }
}

fn decompress_coords(
    data: &[u8],
    precision: f32,
    minint: [i32; 3],
    maxint: [i32; 3],
    mut smallidx: usize,
    out: &mut [[f32; 3]],
) -> Result<(), String> {
    let mut sizeint = [0u32; 3];
    for k in 0..3 {
        let span = (maxint[k] as i64) - (minint[k] as i64) + 1;
        if span <= 0 || span > u32::MAX as i64 {
            return Err("Corrupt XTC frame (invalid minint/maxint bounds)".into());
        }
        sizeint[k] = span as u32;
    }

    let (bitsize, bitsizeint) = if (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00ff_ffff {
        (0, [size_of_int(sizeint[0]), size_of_int(sizeint[1]), size_of_int(sizeint[2])])
    } else {
        (size_of_ints(sizeint), [0, 0, 0])
    };

    let inv_prec_ang = 10.0f32 / precision;
    let mut smallnum = (MAGICINTS[smallidx] / 2) as i32;
    let mut sizesmall = [MAGICINTS[smallidx]; 3];
    let mut br = BitReader::new(data);
    let natoms = out.len();
    let mut i = 0usize;
    let mut run: usize = 0;

    while i < natoms {
        let mut thiscoord = if bitsize == 0 {
            [
                br.read_bits(bitsizeint[0])? as i32,
                br.read_bits(bitsizeint[1])? as i32,
                br.read_bits(bitsizeint[2])? as i32,
            ]
        } else {
            let raw = br.read_ints(sizeint, bitsize)?;
            [raw[0] as i32, raw[1] as i32, raw[2] as i32]
        };
        thiscoord[0] = thiscoord[0].wrapping_add(minint[0]);
        thiscoord[1] = thiscoord[1].wrapping_add(minint[1]);
        thiscoord[2] = thiscoord[2].wrapping_add(minint[2]);

        let mut prevcoord = thiscoord;

        let flag = br.read_bits(1)?;
        let mut is_smaller: i32 = 0;
        if flag == 1 {
            let r = br.read_bits(5)? as usize;
            is_smaller = (r % 3) as i32 - 1;
            run = r - (r % 3);
        }

        if run > 0 {
            let mut k = 0usize;
            while k < run {
                let d = br.read_ints(sizesmall, smallidx as u32)?;
                thiscoord = [
                    (d[0] as i32).wrapping_add(prevcoord[0]).wrapping_sub(smallnum),
                    (d[1] as i32).wrapping_add(prevcoord[1]).wrapping_sub(smallnum),
                    (d[2] as i32).wrapping_add(prevcoord[2]).wrapping_sub(smallnum),
                ];
                if k == 0 {
                    std::mem::swap(&mut thiscoord, &mut prevcoord);
                    if i >= natoms {
                        return Err("Corrupt XTC frame (run-length atom overflow)".into());
                    }
                    out[i] = [
                        prevcoord[0] as f32 * inv_prec_ang,
                        prevcoord[1] as f32 * inv_prec_ang,
                        prevcoord[2] as f32 * inv_prec_ang,
                    ];
                    i += 1;
                } else {
                    prevcoord = thiscoord;
                }
                if i >= natoms {
                    return Err("Corrupt XTC frame (run-length atom overflow)".into());
                }
                out[i] = [
                    thiscoord[0] as f32 * inv_prec_ang,
                    thiscoord[1] as f32 * inv_prec_ang,
                    thiscoord[2] as f32 * inv_prec_ang,
                ];
                i += 1;
                k += 3;
            }
        } else {
            out[i] = [
                thiscoord[0] as f32 * inv_prec_ang,
                thiscoord[1] as f32 * inv_prec_ang,
                thiscoord[2] as f32 * inv_prec_ang,
            ];
            i += 1;
        }

        let next_idx = (smallidx as i32 + is_smaller)
            .clamp(FIRSTIDX as i32, (MAGICINTS.len() - 1) as i32) as usize;
        if next_idx != smallidx {
            smallidx = next_idx;
            let sz = MAGICINTS[smallidx];
            smallnum = (sz / 2) as i32;
            sizesmall = [sz, sz, sz];
        }
    }

    Ok(())
}

#[inline]
fn read_be_i32(b: &[u8]) -> i32 {
    i32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn read_be_i64(b: &[u8]) -> i64 {
    i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

#[inline]
fn read_be_f32(b: &[u8]) -> f32 {
    f32::from_be_bytes([b[0], b[1], b[2], b[3]])
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    struct BitWriter {
        out: Vec<u8>,
        bit_buf: u64,
        bits_used: u32,
    }

    impl BitWriter {
        fn new() -> Self {
            Self { out: Vec::new(), bit_buf: 0, bits_used: 0 }
        }

        fn write_bits(&mut self, val: u32, nbits: u32) {
            if nbits == 0 {
                return;
            }
            let mask = if nbits == 32 { u64::from(u32::MAX) } else { (1u64 << nbits) - 1 };
            self.bit_buf = (self.bit_buf << nbits) | ((val as u64) & mask);
            self.bits_used += nbits;
            while self.bits_used >= 8 {
                self.bits_used -= 8;
                self.out.push((self.bit_buf >> self.bits_used) as u8);
            }
        }

        fn write_ints(&mut self, sizes: [u32; 3], mut num_of_bits: u32, nums: [u32; 3]) {
            let mut val: u128 = ((nums[0] as u128) * (sizes[1] as u128) + (nums[1] as u128))
                * (sizes[2] as u128)
                + (nums[2] as u128);
            while num_of_bits > 8 {
                self.write_bits((val & 0xff) as u32, 8);
                val >>= 8;
                num_of_bits -= 8;
            }
            if num_of_bits > 0 {
                self.write_bits(val as u32, num_of_bits);
            }
        }

        fn finish(mut self) -> Vec<u8> {
            if self.bits_used > 0 {
                self.out.push((self.bit_buf << (8 - self.bits_used)) as u8);
            }
            self.out
        }
    }

    /// Builds a valid binary XTC stream for unit/integration tests (coords in Å, box in Å).
    pub(crate) fn build_synthetic_xtc(
        frames: &[Vec<[f32; 3]>],
        boxes_ang: &[[[f32; 3]; 3]],
        precision: f32,
        use_magic_2023: bool,
        enable_runs: bool,
    ) -> Vec<u8> {
        let mut out = Vec::new();
        let magic = if use_magic_2023 { XTC_MAGIC_2023 } else { XTC_MAGIC_1995 };

        for (fi, coords_ang) in frames.iter().enumerate() {
            let natoms = coords_ang.len();
            out.extend_from_slice(&magic.to_be_bytes());
            out.extend_from_slice(&(natoms as i32).to_be_bytes());
            out.extend_from_slice(&((fi as i32) * 10).to_be_bytes());
            out.extend_from_slice(&((fi as f32) * 2.5).to_be_bytes());
            let b = boxes_ang[fi];
            for row in &b {
                for &v in row {
                    out.extend_from_slice(&(v * 0.1).to_be_bytes());
                }
            }
            out.extend_from_slice(&(natoms as i32).to_be_bytes());

            if natoms <= 9 {
                for p in coords_ang {
                    out.extend_from_slice(&(p[0] * 0.1).to_be_bytes());
                    out.extend_from_slice(&(p[1] * 0.1).to_be_bytes());
                    out.extend_from_slice(&(p[2] * 0.1).to_be_bytes());
                }
                continue;
            }

            let quant: Vec<[i32; 3]> = coords_ang
                .iter()
                .map(|p| {
                    [
                        (p[0] * 0.1 * precision).round() as i32,
                        (p[1] * 0.1 * precision).round() as i32,
                        (p[2] * 0.1 * precision).round() as i32,
                    ]
                })
                .collect();

            let mut minint = [i32::MAX; 3];
            let mut maxint = [i32::MIN; 3];
            for q in &quant {
                for k in 0..3 {
                    minint[k] = minint[k].min(q[k]);
                    maxint[k] = maxint[k].max(q[k]);
                }
            }
            let sizeint = [0, 1, 2].map(|k| (maxint[k] as i64 - minint[k] as i64 + 1) as u32);
            let (bitsize, bitsizeint) = if (sizeint[0] | sizeint[1] | sizeint[2]) > 0x00ff_ffff {
                (0, [size_of_int(sizeint[0]), size_of_int(sizeint[1]), size_of_int(sizeint[2])])
            } else {
                (size_of_ints(sizeint), [0, 0, 0])
            };

            let smallidx: usize = 20; // MAGICINTS[20] = 101 -> delta range [-50..+50]
            let smallnum = (MAGICINTS[smallidx] / 2) as i32;
            let sizesmall = [MAGICINTS[smallidx]; 3];

            let mut bw = BitWriter::new();
            let mut prev_run: usize = 0;
            let mut i = 0usize;
            while i < natoms {
                // Check if we can pack a run (atom i+1 as base, delta atom i, then subsequent deltas)
                let mut can_run = false;
                let mut run_deltas: Vec<[u32; 3]> = Vec::new();
                if enable_runs && i + 1 < natoms {
                    let a0 = quant[i];
                    let a1 = quant[i + 1];
                    let d0 = [a0[0] - a1[0] + smallnum, a0[1] - a1[1] + smallnum, a0[2] - a1[2] + smallnum];
                    if d0.iter().all(|&v| v >= 0 && (v as u32) < MAGICINTS[smallidx]) {
                        can_run = true;
                        run_deltas.push([d0[0] as u32, d0[1] as u32, d0[2] as u32]);
                        // After k=0 swap, prevcoord becomes a0, so atom i+2 is relative to a0
                        let mut prev = a0;
                        let mut j = i + 2;
                        while j < natoms && run_deltas.len() < 8 {
                            let aj = quant[j];
                            let dj = [aj[0] - prev[0] + smallnum, aj[1] - prev[1] + smallnum, aj[2] - prev[2] + smallnum];
                            if dj.iter().all(|&v| v >= 0 && (v as u32) < MAGICINTS[smallidx]) {
                                run_deltas.push([dj[0] as u32, dj[1] as u32, dj[2] as u32]);
                                prev = aj;
                                j += 1;
                            } else {
                                break;
                            }
                        }
                    }
                }

                if can_run {
                    let base = quant[i + 1];
                    let rel = [
                        (base[0] - minint[0]) as u32,
                        (base[1] - minint[1]) as u32,
                        (base[2] - minint[2]) as u32,
                    ];
                    if bitsize == 0 {
                        for k in 0..3 { bw.write_bits(rel[k], bitsizeint[k]); }
                    } else {
                        bw.write_ints(sizeint, bitsize, rel);
                    }
                    let cur_run = run_deltas.len() * 3;
                    if cur_run != prev_run {
                        bw.write_bits(1, 1);
                        let run_code = cur_run as u32 + 1; // is_smaller = 0
                        bw.write_bits(run_code, 5);
                        prev_run = cur_run;
                    } else {
                        bw.write_bits(0, 1);
                    }
                    for d in &run_deltas {
                        bw.write_ints(sizesmall, smallidx as u32, *d);
                    }
                    i += 1 + run_deltas.len();
                } else {
                    let cur = quant[i];
                    let rel = [
                        (cur[0] - minint[0]) as u32,
                        (cur[1] - minint[1]) as u32,
                        (cur[2] - minint[2]) as u32,
                    ];
                    if bitsize == 0 {
                        for k in 0..3 { bw.write_bits(rel[k], bitsizeint[k]); }
                    } else {
                        bw.write_ints(sizeint, bitsize, rel);
                    }
                    if prev_run != 0 {
                        bw.write_bits(1, 1);
                        bw.write_bits(1, 5); // run = 0, is_smaller = 0
                        prev_run = 0;
                    } else {
                        bw.write_bits(0, 1);
                    }
                    i += 1;
                }
            }

            let payload = bw.finish();
            out.extend_from_slice(&precision.to_be_bytes());
            for v in minint { out.extend_from_slice(&v.to_be_bytes()); }
            for v in maxint { out.extend_from_slice(&v.to_be_bytes()); }
            out.extend_from_slice(&(smallidx as i32).to_be_bytes());
            if use_magic_2023 {
                out.extend_from_slice(&(payload.len() as i64).to_be_bytes());
            } else {
                out.extend_from_slice(&(payload.len() as i32).to_be_bytes());
            }
            out.extend_from_slice(&payload);
            let pad = (4 - (payload.len() % 4)) % 4;
            out.resize(out.len() + pad, 0);
        }
        out
    }

    #[test]
    fn xtc_reader_uncompressed_compressed_runs_magic2023_and_errors() {
        // 1. Uncompressed small system (natoms = 3 <= 9)
        let small_frames = vec![
            vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            vec![[0.5, 0.5, 0.5], [1.5, 0.5, 0.5], [0.5, 1.5, 0.5]],
        ];
        let small_boxes = [
            [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
            [[10.5, 0.0, 0.0], [0.0, 11.5, 0.0], [0.0, 0.0, 12.5]],
        ];
        let bytes = build_synthetic_xtc(&small_frames, &small_boxes, 1000.0, false, false);
        let len = bytes.len() as u64;
        let mut r = XtcReader::open(std::io::Cursor::new(bytes), len).unwrap();
        assert_eq!(r.hdr.natom, 3);
        assert_eq!(r.hdr.n_frames, 2);
        let mut out = vec![[0.0f32; 3]; 3];
        let m1 = r.read_frame(1, &mut out).unwrap();
        assert!((m1.time_ps - 2.5).abs() < 1e-5);
        assert_eq!(m1.step, 10);
        assert!((m1.cell.unwrap()[0] - 10.5).abs() < 1e-4);
        for (a, b) in out.iter().zip(&small_frames[1]) {
            assert!((a[0] - b[0]).abs() < 1e-4 && (a[1] - b[1]).abs() < 1e-4 && (a[2] - b[2]).abs() < 1e-4);
        }

        // 2. Compressed system (12 atoms = 4 clustered water-like triplets -> exercises run > 0 & pair swap)
        let mut water_frames = Vec::new();
        let mut water_boxes = Vec::new();
        for f in 0..3 {
            let shift = f as f32 * 0.5;
            let mut coords = Vec::new();
            for m in 0..4 {
                let ox = m as f32 * 4.0 + shift;
                let oy = m as f32 * 1.5;
                let oz = -2.0 + shift;
                coords.push([ox, oy, oz]);               // O
                coords.push([ox + 0.30, oy + 0.10, oz]); // H1 (close to O -> triggers swap)
                coords.push([ox - 0.20, oy + 0.25, oz]); // H2 (close to O -> triggers 2nd delta in run)
            }
            water_frames.push(coords);
            // Triclinic box with gamma = 60 deg
            water_boxes.push([
                [20.0 + shift, 0.0, 0.0],
                [10.0, 17.320508, 0.0],
                [0.0, 0.0, 22.0 + shift],
            ]);
        }

        for &use_2023 in &[false, true] {
            let mut cbytes = build_synthetic_xtc(&water_frames, &water_boxes, 1000.0, use_2023, true);
            cbytes.extend_from_slice(&[0u8; 30]); // truncated tail frame ignored cleanly
            let clen = cbytes.len() as u64;
            let mut cr = XtcReader::open(std::io::Cursor::new(cbytes), clen).unwrap();
            assert_eq!(cr.hdr.natom, 12);
            assert_eq!(cr.hdr.n_frames, 3);
            assert!(cr.hdr.truncated_note.is_some());
            let mut cout = vec![[0.0f32; 3]; 12];
            for fi in [2, 0, 1] {
                let meta = cr.read_frame(fi, &mut cout).unwrap();
                let cell = meta.cell.expect("triclinic XTC box should decode");
                assert!((cell[0] - (20.0 + fi as f64 * 0.5)).abs() < 1e-3);
                assert!((cell[5] - 60.0).abs() < 1e-2, "gamma={}", cell[5]);
                for (k, (got, exp)) in cout.iter().zip(&water_frames[fi]).enumerate() {
                    assert!(
                        (got[0] - exp[0]).abs() < 0.02
                            && (got[1] - exp[1]).abs() < 0.02
                            && (got[2] - exp[2]).abs() < 0.02,
                        "magic2023={use_2023} frame {fi} atom {k}: got {got:?} vs exp {exp:?}"
                    );
                }
            }
        }

        // 3. Large coordinate span (bitsize == 0 branch, span > 0x00ff_ffff)
        let mut wide = vec![[0.0f32; 3]; 10];
        wide[9] = [200_000.0, -50_000.0, 100_000.0];
        let wbytes = build_synthetic_xtc(
            &[wide.clone()],
            &[[[0.0; 3]; 3]],
            1000.0,
            false,
            false,
        );
        let wlen = wbytes.len() as u64;
        let mut wr = XtcReader::open(std::io::Cursor::new(wbytes), wlen).unwrap();
        let mut wout = vec![[0.0f32; 3]; 10];
        let wmeta = wr.read_frame(0, &mut wout).unwrap();
        assert!(wmeta.cell.is_none());
        assert!((wout[9][0] - 200_000.0).abs() < 0.1);
        assert!((wout[9][1] - (-50_000.0)).abs() < 0.1);

        // 4. Reject invalid/corrupt files cleanly
        assert!(XtcReader::open(std::io::Cursor::new(b"not an xtc file".to_vec()), 15).is_err());
        let mut bad = vec![0u8; 100];
        bad[0..4].copy_from_slice(&1234i32.to_be_bytes());
        assert!(XtcReader::open(std::io::Cursor::new(bad), 100).is_err());
    }
}
