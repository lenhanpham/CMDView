//! Bộ phân tích và dựng phông TrueType (`.ttf`) thuần Rust có khử răng cưa mượt, tự thích ứng mọi mức DPI.
//! Không cần crate ngoài; tự tìm phông hệ thống (Segoe UI trên Windows, Ubuntu/DejaVu/Liberation trên Linux),
//! và tự động lùi về `font8x8` nếu môi trường không có file phông `.ttf`.

use font8x8::UnicodeFonts;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};

#[derive(Clone)]
pub(crate) struct RasterGlyph {
    pub(crate) w: i32,
    pub(crate) h: i32,
    /// Độ lệch ngang (pixel) từ vị trí con trỏ `cursor_x` tới mép trái bitmap
    pub(crate) xmin: i32,
    /// Độ lệch dọc (pixel, chiều dương hướng xuống) từ đường cơ sở `baseline_y` tới mép trên bitmap
    pub(crate) ymin: i32,
    pub(crate) advance: f32,
    pub(crate) alpha: Vec<u8>,
}

struct TtfFont {
    data: Vec<u8>,
    units_per_em: f32,
    cap_height: f32,
    num_glyphs: u16,
    num_hmetrics: u16,
    index_to_loc_format: i16,
    cmap_subtable: usize,
    cmap_format: u16,
    hmtx_off: usize,
    loca_off: usize,
    glyf_off: usize,
    glyf_len: usize,
    kern_pairs: HashMap<(u16, u16), i16>,
}

#[derive(Clone, Copy)]
struct OutlinePt {
    x: f32,
    y: f32,
    on_curve: bool,
}

struct FontEngine {
    regular: Option<TtfFont>,
    bold: Option<TtfFont>,
    cache: HashMap<(char, u16, bool), RasterGlyph>,
}

static ENGINE: OnceLock<Mutex<FontEngine>> = OnceLock::new();

fn engine() -> &'static Mutex<FontEngine> {
    ENGINE.get_or_init(|| Mutex::new(FontEngine::load_system()))
}

/// Kiểm tra xem hệ thống đã nạp được phông TrueType mượt hay chưa.
#[cfg(test)]
pub(crate) fn has_ttf() -> bool {
    engine().lock().ok().is_some_and(|e| e.regular.is_some())
}

/// Chiều cao chữ in hoa (pixel) tương ứng với cỡ `px_size` (em-height).
pub(crate) fn cap_height(px_size: f32, bold: bool) -> f32 {
    if let Ok(eng) = engine().lock() {
        if let Some(f) = eng.font_for(bold) {
            return f.cap_height * (px_size / f.units_per_em);
        }
    }
    px_size * 0.72
}

/// Đo chiều rộng (pixel) của chuỗi văn bản tại cỡ chữ `px_size`.
pub(crate) fn measure_text(text: &str, px_size: f32, bold: bool) -> f32 {
    let Ok(mut eng) = engine().lock() else { return 0.0 };
    if eng.regular.is_none() {
        return measure_fallback_8x8(text, px_size);
    }
    let mut x = 0.0f32;
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            x += eng.kerning(p, ch, px_size, bold);
        }
        x += eng.glyph(ch, px_size, bold).advance;
        prev = Some(ch);
    }
    x
}

/// Lấy danh sách glyph đã dựng kèm vị trí ngang (pixel) cho từng ký tự để vẽ trực tiếp lên `Canvas`.
pub(crate) fn layout_glyphs(text: &str, px_size: f32, bold: bool) -> Option<Vec<(f32, RasterGlyph)>> {
    let mut eng = engine().lock().ok()?;
    if eng.regular.is_none() {
        return None;
    }
    let mut out = Vec::with_capacity(text.len());
    let mut x = 0.0f32;
    let mut prev: Option<char> = None;
    for ch in text.chars() {
        if let Some(p) = prev {
            x += eng.kerning(p, ch, px_size, bold);
        }
        let g = eng.glyph(ch, px_size, bold).clone();
        let adv = g.advance;
        out.push((x, g));
        x += adv;
        prev = Some(ch);
    }
    Some(out)
}

fn measure_fallback_8x8(text: &str, px_size: f32) -> f32 {
    let scale = (px_size / 12.0).max(0.75);
    let mut cursor = 0.0f32;
    for ch in text.chars() {
        if ch == ' ' {
            cursor += 4.0 * scale;
            continue;
        }
        let Some(glyph) = font8x8::BASIC_FONTS.get(ch) else { continue };
        let (mut min_c, mut max_c) = (8i32, -1i32);
        for &bits in &glyph {
            for col in 0..8 {
                if bits >> col & 1 != 0 {
                    min_c = min_c.min(col);
                    max_c = max_c.max(col);
                }
            }
        }
        if max_c >= min_c {
            cursor += (max_c - min_c + 2) as f32 * scale;
        } else {
            cursor += 4.0 * scale;
        }
    }
    (cursor - scale).max(0.0)
}

impl FontEngine {
    fn load_system() -> Self {
        let mut reg_candidates: Vec<PathBuf> = Vec::new();
        let mut bold_candidates: Vec<PathBuf> = Vec::new();

        if let Ok(windir) = std::env::var("WINDIR") {
            let dir = PathBuf::from(windir).join("Fonts");
            for name in ["segoeui.ttf", "arial.ttf", "calibri.ttf", "tahoma.ttf", "verdana.ttf"] {
                reg_candidates.push(dir.join(name));
            }
            // Segoe UI Semibold (weight 600) khớp với đề xuất Medium 500–600
            for name in ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf", "calibrib.ttf", "tahomabd.ttf"] {
                bold_candidates.push(dir.join(name));
            }
        }
        // Đường dẫn chuẩn Windows dự phòng
        for name in ["segoeui.ttf", "arial.ttf", "calibri.ttf"] {
            reg_candidates.push(PathBuf::from(format!("C:\\Windows\\Fonts\\{name}")));
        }
        for name in ["seguisb.ttf", "segoeuib.ttf", "arialbd.ttf"] {
            bold_candidates.push(PathBuf::from(format!("C:\\Windows\\Fonts\\{name}")));
        }

        // Đường dẫn chuẩn Linux & macOS
        for p in [
            "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
            "/usr/share/fonts/TTF/DejaVuSans.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/Library/Fonts/Arial.ttf",
        ] {
            reg_candidates.push(PathBuf::from(p));
        }
        for p in [
            "/usr/share/fonts/truetype/inter/Inter-Medium.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf",
            "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf",
            "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/Library/Fonts/Arial Bold.ttf",
        ] {
            bold_candidates.push(PathBuf::from(p));
        }

        let regular = reg_candidates
            .iter()
            .find_map(|p| std::fs::read(p).ok().and_then(TtfFont::parse));
        let bold = bold_candidates
            .iter()
            .find_map(|p| std::fs::read(p).ok().and_then(TtfFont::parse));

        Self {
            regular,
            bold,
            cache: HashMap::new(),
        }
    }

    fn font_for(&self, bold: bool) -> Option<&TtfFont> {
        if bold {
            self.bold.as_ref().or(self.regular.as_ref())
        } else {
            self.regular.as_ref()
        }
    }

    fn kerning(&self, left: char, right: char, px_size: f32, bold: bool) -> f32 {
        let Some(f) = self.font_for(bold) else { return 0.0 };
        let l = f.glyph_index(left);
        let r = f.glyph_index(right);
        f.kern_pairs
            .get(&(l, r))
            .map_or(0.0, |&v| v as f32 * (px_size / f.units_per_em))
    }

    fn glyph(&mut self, ch: char, px_size: f32, bold: bool) -> &RasterGlyph {
        let size_key = (px_size.clamp(6.0, 200.0) * 4.0).round() as u16;
        let key = (ch, size_key, bold);
        if !self.cache.contains_key(&key) {
            let quantized_px = size_key as f32 / 4.0;
            let raster = self
                .font_for(bold)
                .map(|f| f.rasterize_char(ch, quantized_px))
                .unwrap_or(RasterGlyph {
                    w: 0,
                    h: 0,
                    xmin: 0,
                    ymin: 0,
                    advance: quantized_px * 0.5,
                    alpha: Vec::new(),
                });
            // Giữ kích thước cache gọn gàng nếu người dùng thay đổi nhiều cỡ DPI
            if self.cache.len() > 4096 {
                self.cache.clear();
            }
            self.cache.insert(key, raster);
        }
        &self.cache[&key]
    }
}

#[inline]
fn u16_be(data: &[u8], off: usize) -> Option<u16> {
    let b = data.get(off..off + 2)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

#[inline]
fn i16_be(data: &[u8], off: usize) -> Option<i16> {
    let b = data.get(off..off + 2)?;
    Some(i16::from_be_bytes([b[0], b[1]]))
}

#[inline]
fn u32_be(data: &[u8], off: usize) -> Option<u32> {
    let b = data.get(off..off + 4)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

impl TtfFont {
    fn parse(data: Vec<u8>) -> Option<Self> {
        let sfnt = u32_be(&data, 0)?;
        if sfnt != 0x0001_0000 && sfnt != 0x7472_7565 {
            return None;
        }
        let num_tables = u16_be(&data, 4)? as usize;
        let mut tables: HashMap<[u8; 4], (usize, usize)> = HashMap::with_capacity(num_tables);
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            let tag: [u8; 4] = data.get(rec..rec + 4)?.try_into().ok()?;
            let off = u32_be(&data, rec + 8)? as usize;
            let len = u32_be(&data, rec + 12)? as usize;
            if off.checked_add(len)? <= data.len() {
                tables.insert(tag, (off, len));
            }
        }

        // Bỏ qua variable font (`fvar`) vì `glyf` gốc thường là nét siêu mảnh (Thin)
        if tables.contains_key(b"fvar") {
            return None;
        }
        let &(head_off, _) = tables.get(b"head")?;
        let &(maxp_off, _) = tables.get(b"maxp")?;
        let &(hhea_off, _) = tables.get(b"hhea")?;
        let &(hmtx_off, _) = tables.get(b"hmtx")?;
        let &(cmap_off, _) = tables.get(b"cmap")?;
        let &(loca_off, _) = tables.get(b"loca")?;
        let &(glyf_off, glyf_len) = tables.get(b"glyf")?;

        let units_per_em = u16_be(&data, head_off + 18)? as f32;
        if units_per_em <= 0.0 {
            return None;
        }
        let index_to_loc_format = i16_be(&data, head_off + 50)?;
        let num_glyphs = u16_be(&data, maxp_off + 4)?;
        let ascent = i16_be(&data, hhea_off + 4)? as f32;
        let num_hmetrics = u16_be(&data, hhea_off + 34)?;
        if num_hmetrics == 0 {
            return None;
        }

        // Chọn bảng cmap Unicode tốt nhất (Format 12 ưu tiên hơn Format 4)
        let cmap_count = u16_be(&data, cmap_off + 2)? as usize;
        let mut best_cmap: Option<(u8, usize, u16)> = None;
        for i in 0..cmap_count {
            let rec = cmap_off + 4 + i * 8;
            let pid = u16_be(&data, rec)?;
            let eid = u16_be(&data, rec + 2)?;
            let sub_off = cmap_off + u32_be(&data, rec + 4)? as usize;
            let fmt = u16_be(&data, sub_off)?;
            let prio = match (pid, eid, fmt) {
                (3, 10, 12) | (0, 4, 12) => 4,
                (3, 1, 4) | (0, 3, 4) => 3,
                (_, _, 12) => 2,
                (_, _, 4) => 1,
                _ => 0,
            };
            if prio > best_cmap.map_or(0, |b| b.0) {
                best_cmap = Some((prio, sub_off, fmt));
            }
        }
        let (_, cmap_subtable, cmap_format) = best_cmap?;

        // Đọc cặp kerning (bảng `kern` Format 0 nếu có)
        let mut kern_pairs = HashMap::new();
        if let Some(&(kern_off, _)) = tables.get(b"kern") {
            if u16_be(&data, kern_off) == Some(0) {
                let n_sub = u16_be(&data, kern_off + 2).unwrap_or(0) as usize;
                let mut cur = kern_off + 4;
                for _ in 0..n_sub {
                    let Some(sub_len) = u16_be(&data, cur + 2).map(|v| v as usize) else { break };
                    let cov = u16_be(&data, cur + 4).unwrap_or(0);
                    if (cov >> 8) == 0 && (cov & 1) != 0 {
                        let n_pairs = u16_be(&data, cur + 6).unwrap_or(0) as usize;
                        let p0 = cur + 14;
                        for k in 0..n_pairs {
                            let o = p0 + k * 6;
                            if let (Some(l), Some(r), Some(v)) =
                                (u16_be(&data, o), u16_be(&data, o + 2), i16_be(&data, o + 4))
                            {
                                kern_pairs.insert((l, r), v);
                            }
                        }
                    }
                    if sub_len == 0 {
                        break;
                    }
                    cur += sub_len;
                }
            }
        }

        let mut font = Self {
            data,
            units_per_em,
            cap_height: ascent * 0.78,
            num_glyphs,
            num_hmetrics,
            index_to_loc_format,
            cmap_subtable,
            cmap_format,
            hmtx_off,
            loca_off,
            glyf_off,
            glyf_len,
            kern_pairs,
        };
        // Đo chính xác chiều cao chữ in hoa 'H' từ hình học glyph thực
        let h_gid = font.glyph_index('H');
        if let Some(contours) = font.load_glyph_contours(h_gid, 0) {
            let ymax = contours
                .iter()
                .flat_map(|c| c.iter())
                .map(|p| p.y)
                .fold(0.0f32, f32::max);
            if ymax > 0.0 {
                font.cap_height = ymax;
            }
        }
        Some(font)
    }

    fn glyph_index(&self, ch: char) -> u16 {
        let cp = ch as u32;
        if self.cmap_format == 12 {
            let st = self.cmap_subtable;
            let n = u32_be(&self.data, st + 12).unwrap_or(0) as usize;
            let (mut lo, mut hi) = (0usize, n);
            while lo < hi {
                let mid = (lo + hi) / 2;
                let g = st + 16 + mid * 12;
                let start = u32_be(&self.data, g).unwrap_or(u32::MAX);
                let end = u32_be(&self.data, g + 4).unwrap_or(0);
                if cp < start {
                    hi = mid;
                } else if cp > end {
                    lo = mid + 1;
                } else {
                    let sgid = u32_be(&self.data, g + 8).unwrap_or(0);
                    return (sgid + (cp - start)).min(u16::MAX as u32) as u16;
                }
            }
            return 0;
        }
        if self.cmap_format == 4 && cp <= 0xFFFF {
            let st = self.cmap_subtable;
            let seg_x2 = u16_be(&self.data, st + 6).unwrap_or(0) as usize;
            let segs = seg_x2 / 2;
            let end_base = st + 14;
            let start_base = end_base + seg_x2 + 2;
            let delta_base = start_base + seg_x2;
            let range_base = delta_base + seg_x2;
            let cp16 = cp as u16;
            for i in 0..segs {
                let end = u16_be(&self.data, end_base + i * 2).unwrap_or(0);
                if cp16 > end {
                    continue;
                }
                let start = u16_be(&self.data, start_base + i * 2).unwrap_or(u16::MAX);
                if cp16 < start {
                    return 0;
                }
                let delta = i16_be(&self.data, delta_base + i * 2).unwrap_or(0);
                let roff = u16_be(&self.data, range_base + i * 2).unwrap_or(0) as usize;
                if roff == 0 {
                    return (cp16 as i32 + delta as i32).rem_euclid(65536) as u16;
                }
                let g_off = range_base + i * 2 + roff + 2 * (cp16 - start) as usize;
                let raw = u16_be(&self.data, g_off).unwrap_or(0);
                if raw == 0 {
                    return 0;
                }
                return (raw as i32 + delta as i32).rem_euclid(65536) as u16;
            }
        }
        0
    }

    fn advance_width(&self, gid: u16) -> f32 {
        let idx = gid.min(self.num_hmetrics - 1) as usize;
        u16_be(&self.data, self.hmtx_off + idx * 4).unwrap_or(0) as f32
    }

    fn glyph_slice(&self, gid: u16) -> Option<(usize, usize)> {
        if gid >= self.num_glyphs {
            return None;
        }
        let g = gid as usize;
        let (s, e) = if self.index_to_loc_format == 0 {
            let s = u16_be(&self.data, self.loca_off + g * 2)? as usize * 2;
            let e = u16_be(&self.data, self.loca_off + (g + 1) * 2)? as usize * 2;
            (s, e)
        } else {
            let s = u32_be(&self.data, self.loca_off + g * 4)? as usize;
            let e = u32_be(&self.data, self.loca_off + (g + 1) * 4)? as usize;
            (s, e)
        };
        if s >= e || e > self.glyf_len {
            return None;
        }
        Some((self.glyf_off + s, self.glyf_off + e))
    }

    fn load_glyph_contours(&self, gid: u16, depth: u8) -> Option<Vec<Vec<OutlinePt>>> {
        if depth > 8 {
            return None;
        }
        let (start, end) = self.glyph_slice(gid)?;
        let n_contours = i16_be(&self.data, start)?;
        if n_contours >= 0 {
            let n = n_contours as usize;
            if n == 0 {
                return Some(Vec::new());
            }
            let mut ends = Vec::with_capacity(n);
            for i in 0..n {
                ends.push(u16_be(&self.data, start + 10 + i * 2)? as usize);
            }
            let n_pts = *ends.last()? + 1;
            let instr_off = start + 10 + n * 2;
            let instr_len = u16_be(&self.data, instr_off)? as usize;
            let mut cur = instr_off + 2 + instr_len;

            let mut flags = Vec::with_capacity(n_pts);
            while flags.len() < n_pts && cur < end {
                let fl = self.data[cur];
                cur += 1;
                flags.push(fl);
                if fl & 0x08 != 0 && cur < end {
                    let rep = self.data[cur] as usize;
                    cur += 1;
                    for _ in 0..rep.min(n_pts - flags.len()) {
                        flags.push(fl);
                    }
                }
            }
            if flags.len() != n_pts {
                return None;
            }

            let mut xs = Vec::with_capacity(n_pts);
            let mut x = 0i32;
            for &fl in &flags {
                if fl & 0x02 != 0 {
                    let d = *self.data.get(cur)? as i32;
                    cur += 1;
                    x += if fl & 0x10 != 0 { d } else { -d };
                } else if fl & 0x10 == 0 {
                    x += i16_be(&self.data, cur)? as i32;
                    cur += 2;
                }
                xs.push(x as f32);
            }

            let mut ys = Vec::with_capacity(n_pts);
            let mut y = 0i32;
            for &fl in &flags {
                if fl & 0x04 != 0 {
                    let d = *self.data.get(cur)? as i32;
                    cur += 1;
                    y += if fl & 0x20 != 0 { d } else { -d };
                } else if fl & 0x20 == 0 {
                    y += i16_be(&self.data, cur)? as i32;
                    cur += 2;
                }
                ys.push(y as f32);
            }

            let mut contours = Vec::with_capacity(n);
            let mut p0 = 0usize;
            for end_idx in ends {
                if end_idx >= n_pts || end_idx < p0 {
                    return None;
                }
                let mut c = Vec::with_capacity(end_idx - p0 + 1);
                for i in p0..=end_idx {
                    c.push(OutlinePt {
                        x: xs[i],
                        y: ys[i],
                        on_curve: flags[i] & 0x01 != 0,
                    });
                }
                contours.push(c);
                p0 = end_idx + 1;
            }
            Some(contours)
        } else {
            // Glyph ghép (ví dụ ký tự có dấu như Å, é, ö...)
            let mut contours = Vec::new();
            let mut cur = start + 10;
            while cur + 4 <= end {
                let flags = u16_be(&self.data, cur)?;
                let comp_gid = u16_be(&self.data, cur + 2)?;
                cur += 4;
                let (arg1, arg2) = if flags & 0x0001 != 0 {
                    let a = i16_be(&self.data, cur)? as f32;
                    let b = i16_be(&self.data, cur + 2)? as f32;
                    cur += 4;
                    (a, b)
                } else {
                    let a = *self.data.get(cur)? as i8 as f32;
                    let b = *self.data.get(cur + 1)? as i8 as f32;
                    cur += 2;
                    (a, b)
                };
                let (dx, dy) = if flags & 0x0002 != 0 { (arg1, arg2) } else { (0.0, 0.0) };
                let (mut a, mut b, mut c, mut d) = (1.0f32, 0.0f32, 0.0f32, 1.0f32);
                if flags & 0x0008 != 0 {
                    let s = i16_be(&self.data, cur)? as f32 / 16384.0;
                    cur += 2;
                    a = s;
                    d = s;
                } else if flags & 0x0040 != 0 {
                    a = i16_be(&self.data, cur)? as f32 / 16384.0;
                    d = i16_be(&self.data, cur + 2)? as f32 / 16384.0;
                    cur += 4;
                } else if flags & 0x0080 != 0 {
                    a = i16_be(&self.data, cur)? as f32 / 16384.0;
                    b = i16_be(&self.data, cur + 2)? as f32 / 16384.0;
                    c = i16_be(&self.data, cur + 4)? as f32 / 16384.0;
                    d = i16_be(&self.data, cur + 6)? as f32 / 16384.0;
                    cur += 8;
                }
                if let Some(sub) = self.load_glyph_contours(comp_gid, depth + 1) {
                    for mut contour in sub {
                        for pt in &mut contour {
                            let nx = a * pt.x + c * pt.y + dx;
                            let ny = b * pt.x + d * pt.y + dy;
                            pt.x = nx;
                            pt.y = ny;
                        }
                        contours.push(contour);
                    }
                }
                if flags & 0x0020 == 0 {
                    break;
                }
            }
            Some(contours)
        }
    }

    fn rasterize_char(&self, ch: char, px_size: f32) -> RasterGlyph {
        let gid = self.glyph_index(ch);
        let scale = px_size / self.units_per_em;
        let advance = self.advance_width(gid) * scale;
        let Some(contours) = self.load_glyph_contours(gid, 0) else {
            return RasterGlyph {
                w: 0,
                h: 0,
                xmin: 0,
                ymin: 0,
                advance,
                alpha: Vec::new(),
            };
        };

        // Trải phẳng các đường cong Bézier bậc hai thành đoạn thẳng theo tọa độ màn hình (Y hướng xuống)
        let mut edges: Vec<(f32, f32, f32, f32)> = Vec::new();
        for contour in &contours {
            flatten_contour(contour, scale, &mut edges);
        }
        if edges.is_empty() {
            return RasterGlyph {
                w: 0,
                h: 0,
                xmin: 0,
                ymin: 0,
                advance,
                alpha: Vec::new(),
            };
        }

        let (mut min_x, mut max_x) = (f32::INFINITY, f32::NEG_INFINITY);
        let (mut min_y, mut max_y) = (f32::INFINITY, f32::NEG_INFINITY);
        for &(x0, y0, x1, y1) in &edges {
            min_x = min_x.min(x0).min(x1);
            max_x = max_x.max(x0).max(x1);
            min_y = min_y.min(y0).min(y1);
            max_y = max_y.max(y0).max(y1);
        }
        let ix0 = min_x.floor() as i32;
        let iy0 = min_y.floor() as i32;
        let ix1 = max_x.ceil() as i32;
        let iy1 = max_y.ceil() as i32;
        let w = (ix1 - ix0).max(0);
        let h = (iy1 - iy0).max(0);
        if w == 0 || h == 0 || w > 512 || h > 512 {
            return RasterGlyph {
                w: 0,
                h: 0,
                xmin: 0,
                ymin: 0,
                advance,
                alpha: Vec::new(),
            };
        }

        let alpha = rasterize_edges(&edges, ix0 as f32, iy0 as f32, w as usize, h as usize);
        RasterGlyph {
            w,
            h,
            xmin: ix0,
            ymin: iy0,
            advance,
            alpha,
        }
    }
}

fn flatten_contour(pts: &[OutlinePt], scale: f32, edges: &mut Vec<(f32, f32, f32, f32)>) {
    let n = pts.len();
    if n < 2 {
        return;
    }
    let to_px = |p: OutlinePt| (p.x * scale, -p.y * scale);
    let first = pts[0];
    let last = pts[n - 1];
    let (mut cur, start_idx) = if first.on_curve {
        (to_px(first), 1usize)
    } else if last.on_curve {
        (to_px(last), 0usize)
    } else {
        let a = to_px(last);
        let b = to_px(first);
        (((a.0 + b.0) * 0.5, (a.1 + b.1) * 0.5), 0usize)
    };
    let origin = cur;

    let mut i = start_idx;
    let end = if first.on_curve { n } else if last.on_curve { n - 1 } else { n };
    while i < end {
        let p = pts[i];
        if p.on_curve {
            let next = to_px(p);
            edges.push((cur.0, cur.1, next.0, next.1));
            cur = next;
            i += 1;
        } else {
            let ctrl = to_px(p);
            let next = if i + 1 < end {
                let q = pts[i + 1];
                if q.on_curve {
                    i += 2;
                    to_px(q)
                } else {
                    i += 1;
                    let qp = to_px(q);
                    ((ctrl.0 + qp.0) * 0.5, (ctrl.1 + qp.1) * 0.5)
                }
            } else {
                i += 1;
                origin
            };
            flatten_quad(cur, ctrl, next, edges);
            cur = next;
        }
    }
    if (cur.0 - origin.0).abs() > 1e-5 || (cur.1 - origin.1).abs() > 1e-5 {
        edges.push((cur.0, cur.1, origin.0, origin.1));
    }
}

fn flatten_quad(p0: (f32, f32), p1: (f32, f32), p2: (f32, f32), edges: &mut Vec<(f32, f32, f32, f32)>) {
    let mx = 0.5 * (p0.0 + p2.0) - p1.0;
    let my = 0.5 * (p0.1 + p2.1) - p1.1;
    let dev = mx.hypot(my);
    let steps = ((dev * 4.0).sqrt().ceil() as usize).clamp(2, 16);
    let mut prev = p0;
    for s in 1..=steps {
        let t = s as f32 / steps as f32;
        let u = 1.0 - t;
        let x = u * u * p0.0 + 2.0 * u * t * p1.0 + t * t * p2.0;
        let y = u * u * p0.1 + 2.0 * u * t * p1.1 + t * t * p2.1;
        edges.push((prev.0, prev.1, x, y));
        prev = (x, y);
    }
}

/// Khử răng cưa giải tích theo diện tích phủ từng điểm ảnh (quy tắc non-zero winding).
fn rasterize_edges(edges: &[(f32, f32, f32, f32)], ox: f32, oy: f32, w: usize, h: usize) -> Vec<u8> {
    let mut area = vec![0.0f32; w * h];
    let mut cover = vec![0.0f32; (w + 1) * h];

    let mut add_subseg = |py: usize, xa: f32, xb: f32, dy: f32, dir: f32| {
        let px_f = xa.min(xb).floor();
        let px = px_f as i32;
        let d = dir * dy;
        if px < 0 {
            cover[py * (w + 1)] += d;
        } else if (px as usize) < w {
            let u = px as usize;
            let mid_x = 0.5 * (xa + xb);
            area[py * w + u] += d * ((px + 1) as f32 - mid_x);
            cover[py * (w + 1) + u + 1] += d;
        }
    };

    for &(raw_x0, raw_y0, raw_x1, raw_y1) in edges {
        let (mut x0, mut y0) = (raw_x0 - ox, raw_y0 - oy);
        let (mut x1, mut y1) = (raw_x1 - ox, raw_y1 - oy);
        if (y1 - y0).abs() < 1e-6 {
            continue;
        }
        let dir = if y1 > y0 {
            1.0
        } else {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
            -1.0
        };
        let dx_dy = (x1 - x0) / (y1 - y0);
        let y_start = (y0.floor() as i32).max(0);
        let y_end = ((y1 - 1e-6).floor() as i32).min(h as i32 - 1);
        for py_i in y_start..=y_end {
            let py = py_i as usize;
            let sy0 = y0.max(py_i as f32);
            let sy1 = y1.min((py_i + 1) as f32);
            let dy = sy1 - sy0;
            if dy <= 1e-6 {
                continue;
            }
            let sx0 = x0 + (sy0 - y0) * dx_dy;
            let sx1 = x0 + (sy1 - y0) * dx_dy;
            let c0 = sx0.floor() as i32;
            let c1 = sx1.floor() as i32;
            if c0 == c1 {
                add_subseg(py, sx0, sx1, dy, dir);
            } else {
                // Cắt đoạn ngang qua từng ranh giới cột pixel nguyên để tính chính xác diện tích từng ô
                let (mut cur_x, mut cur_y) = (sx0, sy0);
                let step = if sx1 > sx0 { 1 } else { -1 };
                let dy_dx = dy / (sx1 - sx0);
                let mut col = c0;
                while col != c1 {
                    let next_x = if step > 0 { (col + 1) as f32 } else { col as f32 };
                    let next_y = cur_y + (next_x - cur_x) * dy_dx;
                    add_subseg(py, cur_x, next_x, (next_y - cur_y).abs(), dir);
                    cur_x = next_x;
                    cur_y = next_y;
                    col += step;
                }
                add_subseg(py, cur_x, sx1, (sy1 - cur_y).abs(), dir);
            }
        }
    }

    let mut out = vec![0u8; w * h];
    for py in 0..h {
        let mut acc = 0.0f32;
        for px in 0..w {
            acc += cover[py * (w + 1) + px];
            let cov = (acc + area[py * w + px]).abs().clamp(0.0, 1.0);
            out[py * w + px] = (cov * 255.0 + 0.5) as u8;
        }
    }
    out
}
