//! Bộ mã hóa PNG thuần Rust (DEFLATE Fixed-Huffman + LZ77, hỗ trợ chunk pHYs DPI).

use std::path::Path;

pub fn encode_png(w: u32, h: u32, px: &[u32], dpi: u32) -> Vec<u8> {
    assert_eq!(px.len(), (w as usize) * (h as usize));
    let mut raw = Vec::with_capacity((w as usize) * (h as usize) * 3);
    for &c in px {
        raw.push(((c >> 16) & 255) as u8);
        raw.push(((c >> 8) & 255) as u8);
        raw.push((c & 255) as u8);
    }
    encode_png_raw(w, h, 8, 2, 3, &raw, dpi)
}

/// Encode 8-bit RGBA PNG (`IHDR` color type 6, bit depth 8) with transparent background support.
pub fn encode_png_rgba8(w: u32, h: u32, rgba: &[u8], dpi: u32) -> Vec<u8> {
    assert_eq!(rgba.len(), (w as usize) * (h as usize) * 4);
    encode_png_raw(w, h, 8, 6, 4, rgba, dpi)
}

/// Encode 16-bit RGB PNG (`IHDR` color type 2, bit depth 16, big-endian channels).
pub fn encode_png_rgb16(w: u32, h: u32, rgb16: &[u16], dpi: u32) -> Vec<u8> {
    assert_eq!(rgb16.len(), (w as usize) * (h as usize) * 3);
    let mut raw = Vec::with_capacity(rgb16.len() * 2);
    for &v in rgb16 {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    encode_png_raw(w, h, 16, 2, 6, &raw, dpi)
}

/// Encode 16-bit RGBA PNG (`IHDR` color type 6, bit depth 16, big-endian channels).
pub fn encode_png_rgba16(w: u32, h: u32, rgba16: &[u16], dpi: u32) -> Vec<u8> {
    assert_eq!(rgba16.len(), (w as usize) * (h as usize) * 4);
    let mut raw = Vec::with_capacity(rgba16.len() * 2);
    for &v in rgba16 {
        raw.extend_from_slice(&v.to_be_bytes());
    }
    encode_png_raw(w, h, 16, 6, 8, &raw, dpi)
}

/// Convert sRGB `[r, g, b, a]` floats in `[0, 1]` and encode as 8/16-bit RGB/RGBA PNG.
pub fn encode_pub_png(
    w: u32,
    h: u32,
    srgb_rgba: &[[f32; 4]],
    dpi: u32,
    transparent: bool,
    bit16: bool,
) -> Vec<u8> {
    assert_eq!(srgb_rgba.len(), (w as usize) * (h as usize));
    match (transparent, bit16) {
        (false, false) => {
            let mut raw = Vec::with_capacity(srgb_rgba.len() * 3);
            for &[r, g, b, _] in srgb_rgba {
                raw.push((r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                raw.push((g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                raw.push((b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            encode_png_raw(w, h, 8, 2, 3, &raw, dpi)
        }
        (true, false) => {
            let mut raw = Vec::with_capacity(srgb_rgba.len() * 4);
            for &[r, g, b, a] in srgb_rgba {
                raw.push((r.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                raw.push((g.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                raw.push((b.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
                raw.push((a.clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            }
            encode_png_rgba8(w, h, &raw, dpi)
        }
        (false, true) => {
            let mut rgb16 = Vec::with_capacity(srgb_rgba.len() * 3);
            for &[r, g, b, _] in srgb_rgba {
                rgb16.push((r.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
                rgb16.push((g.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
                rgb16.push((b.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
            }
            encode_png_rgb16(w, h, &rgb16, dpi)
        }
        (true, true) => {
            let mut rgba16 = Vec::with_capacity(srgb_rgba.len() * 4);
            for &[r, g, b, a] in srgb_rgba {
                rgba16.push((r.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
                rgba16.push((g.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
                rgba16.push((b.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
                rgba16.push((a.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16);
            }
            encode_png_rgba16(w, h, &rgba16, dpi)
        }
    }
}

fn encode_png_raw(
    w: u32,
    h: u32,
    bit_depth: u8,
    color_type: u8,
    bpp: usize,
    raw: &[u8],
    dpi: u32,
) -> Vec<u8> {
    let row_bytes = (w as usize) * bpp;
    assert_eq!(raw.len(), row_bytes * (h as usize));
    let mut filtered = Vec::with_capacity((row_bytes + 1) * h as usize);
    for y in 0..h as usize {
        // PNG Sub filter (1): subtract the byte `bpp` bytes to the left
        filtered.push(1);
        let row = &raw[y * row_bytes..(y + 1) * row_bytes];
        for i in 0..row_bytes {
            let left = if i >= bpp { row[i - bpp] } else { 0 };
            filtered.push(row[i].wrapping_sub(left));
        }
    }

    let idat = zlib_compress(&filtered);
    let mut out = Vec::with_capacity(idat.len() + 128);
    out.extend_from_slice(b"\x89PNG\r\n\x1a\n");

    let mut ihdr = [0u8; 13];
    ihdr[0..4].copy_from_slice(&w.to_be_bytes());
    ihdr[4..8].copy_from_slice(&h.to_be_bytes());
    ihdr[8] = bit_depth;
    ihdr[9] = color_type;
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

pub fn save_pub_png(
    path: &Path,
    w: u32,
    h: u32,
    srgb_rgba: &[[f32; 4]],
    dpi: u32,
    transparent: bool,
    bit16: bool,
) -> Result<(), String> {
    let bytes = encode_pub_png(w, h, srgb_rgba, dpi, transparent, bit16);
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
