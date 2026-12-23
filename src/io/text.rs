//! Tiện ích đọc dòng văn bản và phân tích số thực dùng chung cho các parser.

use std::io::BufRead;

pub(crate) fn read_lossy_line<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>) -> Option<String> {
    buf.clear();
    let n = reader.read_until(b'\n', buf).ok()?;
    (n > 0).then(|| String::from_utf8_lossy(buf).into_owned())
}

pub(crate) fn is_dashes(line: &str) -> bool {
    let t = line.trim();
    t.len() >= 10 && t.bytes().all(|b| b == b'-')
}

pub(crate) fn parse_f64(s: &str) -> Option<f64> {
    if let Ok(v) = s.parse::<f64>() {
        return v.is_finite().then_some(v);
    }
    if s.contains('D') || s.contains('d') {
        let fixed = s.replace(['D', 'd'], "E");
        if let Ok(v) = fixed.parse::<f64>() {
            return v.is_finite().then_some(v);
        }
    }
    None
}
