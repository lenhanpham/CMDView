//! Lập chỉ mục vị trí byte (8 B/khung hình) và đọc lười theo yêu cầu cho quỹ đạo XYZ, PDB, GRO và XDATCAR.

use super::{CalcKind, FrameExtras, FrameMeta, FrameSource, Program, RangeSummary, Trajectory};
use crate::chem::symbol;
use crate::io::cell::{parse_cryst1, parse_extxyz_lattice, parse_gro_box};
use crate::io::formats::gro::{parse_gro_atom_names, parse_gro_coords, parse_gro_symbol};
use crate::io::formats::pdb::{parse_pdb_symbol, pdb_line_is_atom};
use crate::io::formats::vasp::{
    parse_poscar_header_with_comment, parse_vec3_f64, poscar_coord_to_canon, PoscarHeader,
};
use crate::io::text::read_lossy_line;
use std::fs::File;
use std::io::{BufRead, BufReader, Seek, SeekFrom};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum TextKind {
    Xyz,
    Pdb,
    Gro,
    Xdatcar,
}

pub(super) struct TextFrameIndex {
    pub(super) file: File,
    pub(super) kind: TextKind,
    pub(super) offsets: Vec<u64>,
    pub(super) start_idx: usize,
    pub(super) interval: usize,
    pub(super) line_buf: Vec<u8>,
    pub(super) xdatcar_hdr: Option<PoscarHeader>,
}

// ============================================================================
// Quỹ đạo đa khung hình XYZ và PDB: lập chỉ mục byte (8 B/khung hình) & đọc lười
// ============================================================================

const INDEX_BUF_CAP: usize = 256 * 1024;

fn read_line_with_pos<R: BufRead>(reader: &mut R, buf: &mut Vec<u8>, pos: &mut u64) -> Option<u64> {
    buf.clear();
    let start = *pos;
    let n = reader.read_until(b'\n', buf).ok()?;
    if n == 0 {
        return None;
    }
    *pos += n as u64;
    Some(start)
}

pub(super) fn index_xyz_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;
    let mut offsets: Vec<u64> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut natom = 0usize;
    let mut truncated_note = None;

    while let Some(line_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) {
        let line_s = String::from_utf8_lossy(&raw);
        let trimmed = line_s.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(n) = trimmed.parse::<usize>() else {
            break;
        };
        if n == 0 {
            break;
        }
        if offsets.is_empty() {
            // Khung hình 0: đọc danh sách nguyên tố
            let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                break;
            };
            let mut syms = Vec::with_capacity(n);
            let mut ok = true;
            for _ in 0..n {
                let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                    ok = false;
                    break;
                };
                let al = String::from_utf8_lossy(&raw);
                let mut it = al.split_whitespace();
                let (Some(s), Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next(), it.next()) else {
                    ok = false;
                    break;
                };
                if x.parse::<f32>().is_err() || y.parse::<f32>().is_err() || z.parse::<f32>().is_err() {
                    ok = false;
                    break;
                }
                syms.push(symbol(s));
            }
            if !ok || syms.len() != n {
                break;
            }
            natom = n;
            symbols = syms;
            offsets.push(line_start);
        } else {
            if n != natom {
                truncated_note = Some(format!(
                    "Stopped XYZ indexing at frame {} (atom count {n} != {natom})",
                    offsets.len() + 1
                ));
                break;
            }
            // Bỏ qua dòng chú thích + n dòng nguyên tử mà không cần phân tích số thực
            let Some(_) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                break;
            };
            let mut complete = true;
            for _ in 0..n {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    complete = false;
                    break;
                }
            }
            if !complete {
                break;
            }
            offsets.push(line_start);
        }
    }

    if offsets.len() < 2 || natom == 0 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    Some(Trajectory {
        program: Program::Xyz,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        xtc_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        conv: Vec::new(),
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Xyz,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
            xdatcar_hdr: None,
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

pub(super) fn index_pdb_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;

    let mut offsets: Vec<u64> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut natom = 0usize;
    let mut frame_start: Option<u64> = None;
    let mut atom_count = 0usize;
    let mut truncated_note = None;

    while let Some(line_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) {
        let is_end = raw.starts_with(b"ENDMDL")
            || (raw.starts_with(b"END") && raw.get(3).is_none_or(|b| b.is_ascii_whitespace()));
        if is_end {
            if atom_count > 0 {
                if offsets.is_empty() {
                    natom = atom_count;
                    offsets.push(frame_start.unwrap_or(0));
                } else if atom_count == natom {
                    offsets.push(frame_start.unwrap_or(0));
                } else {
                    truncated_note = Some(format!(
                        "Stopped PDB indexing at frame {} (atom count {atom_count} != {natom})",
                        offsets.len() + 1
                    ));
                    frame_start = None;
                    atom_count = 0;
                    break;
                }
            }
            frame_start = None;
            atom_count = 0;
            continue;
        }

        if frame_start.is_none()
            && (raw.starts_with(b"MODEL")
                || raw.starts_with(b"REMARK")
                || raw.starts_with(b"CRYST1")
                || raw.starts_with(b"ATOM")
                || raw.starts_with(b"HETATM"))
        {
            frame_start = Some(line_start);
        }

        if pdb_line_is_atom(&raw) {
            if offsets.is_empty() {
                let l = String::from_utf8_lossy(&raw);
                if let (Some(sym), Some(xs), Some(ys), Some(zs)) = (
                    parse_pdb_symbol(&l),
                    l.get(30..38),
                    l.get(38..46),
                    l.get(46..54),
                ) {
                    if xs.trim().parse::<f32>().is_ok()
                        && ys.trim().parse::<f32>().is_ok()
                        && zs.trim().parse::<f32>().is_ok()
                    {
                        symbols.push(sym);
                        atom_count += 1;
                    }
                }
            } else {
                atom_count += 1;
            }
        }
    }

    if atom_count > 0 {
        if offsets.is_empty() {
            natom = atom_count;
            offsets.push(frame_start.unwrap_or(0));
        } else if atom_count == natom {
            offsets.push(frame_start.unwrap_or(0));
        }
    }

    if offsets.len() < 2 || natom == 0 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    Some(Trajectory {
        program: Program::Pdb,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        xtc_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        conv: Vec::new(),
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Pdb,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
            xdatcar_hdr: None,
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

fn is_gro_box_line(line: &str) -> bool {
    let mut count = 0usize;
    for tok in line.split_whitespace() {
        let Ok(v) = tok.parse::<f64>() else {
            return false;
        };
        if !v.is_finite() {
            return false;
        }
        count += 1;
    }
    count == 3 || count == 9
}

pub(super) fn index_gro_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;
    let mut offsets: Vec<u64> = Vec::new();
    let mut symbols: Vec<String> = Vec::new();
    let mut natom = 0usize;
    let mut truncated_note = None;

    loop {
        let Some(mut frame_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
            break;
        };
        let mut first_blank = raw.iter().all(|b| b.is_ascii_whitespace());

        // Read atom-count line; tolerate extra blank lines between frames and at EOF
        let n = loop {
            let Some(next_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
                break None;
            };
            let line_s = String::from_utf8_lossy(&raw);
            if let Ok(cnt) = line_s.trim().parse::<usize>() {
                break (cnt > 0).then_some(cnt);
            }
            if first_blank {
                frame_start = next_start;
                first_blank = raw.iter().all(|b| b.is_ascii_whitespace());
                continue;
            }
            break None;
        };
        let Some(n) = n else {
            break;
        };

        if offsets.is_empty() {
            let mut syms = Vec::with_capacity(n.min(65_536));
            let mut ok = true;
            for _ in 0..n {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    ok = false;
                    break;
                }
                let al = String::from_utf8_lossy(&raw);
                let Some((res, name)) = parse_gro_atom_names(&al) else {
                    ok = false;
                    break;
                };
                if parse_gro_coords(&al).is_none() {
                    ok = false;
                    break;
                }
                syms.push(parse_gro_symbol(&res, &name));
            }
            if !ok || syms.len() != n {
                break;
            }
            // Box line must follow frame 0 for multi-frame GRO
            if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                break;
            }
            let box_s = String::from_utf8_lossy(&raw);
            if !is_gro_box_line(&box_s) {
                break;
            }
            natom = n;
            symbols = syms;
            offsets.push(frame_start);
        } else {
            if n != natom {
                truncated_note = Some(format!(
                    "Stopped GRO indexing at frame {} (atom count {n} != {natom})",
                    offsets.len() + 1
                ));
                break;
            }
            let mut complete = true;
            for _ in 0..n {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    complete = false;
                    break;
                }
            }
            if !complete {
                break;
            }
            if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                break;
            }
            let box_s = String::from_utf8_lossy(&raw);
            if !is_gro_box_line(&box_s) {
                break;
            }
            offsets.push(frame_start);
        }
    }

    if offsets.len() < 2 || natom == 0 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    Some(Trajectory {
        program: Program::Gro,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        xtc_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        conv: Vec::new(),
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Gro,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
            xdatcar_hdr: None,
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

fn is_xdatcar_mode_line(line: &str) -> bool {
    let lower = line.trim_start().to_ascii_lowercase();
    lower.starts_with("direct") || lower.starts_with("cartesian")
}

fn parse_xdatcar_config_label(line: &str) -> Option<String> {
    let lower = line.to_ascii_lowercase();
    if let Some(pos) = lower.find("configuration=") {
        let rest = line[pos + "configuration=".len()..].trim();
        if !rest.is_empty() {
            return Some(format!("Config {rest}"));
        }
    }
    None
}

fn read_xdatcar_header_tracked<R: BufRead>(
    first_line: &str,
    reader: &mut R,
    raw: &mut Vec<u8>,
    pos: &mut u64,
) -> Option<PoscarHeader> {
    let mut header_bytes = Vec::with_capacity(512);
    for _ in 0..5 {
        read_line_with_pos(reader, raw, pos)?;
        header_bytes.extend_from_slice(raw);
    }
    let line6 = String::from_utf8_lossy(raw);
    let toks6: Vec<&str> = line6.split_whitespace().collect();
    let is_vasp4 = !toks6.is_empty() && toks6.iter().all(|t| t.parse::<usize>().is_ok());
    if !is_vasp4 {
        read_line_with_pos(reader, raw, pos)?;
        header_bytes.extend_from_slice(raw);
    }
    let mut cur = std::io::Cursor::new(header_bytes);
    let mut tmp = Vec::with_capacity(128);
    parse_poscar_header_with_comment(first_line, &mut cur, &mut tmp)
}

pub(super) fn index_xdatcar_file(mut file: File) -> Option<Trajectory> {
    file.seek(SeekFrom::Start(0)).ok()?;
    let mut reader = BufReader::with_capacity(INDEX_BUF_CAP, file);
    let mut raw = Vec::with_capacity(256);
    let mut pos = 0u64;

    read_line_with_pos(&mut reader, &mut raw, &mut pos)?;
    let first_comment = String::from_utf8_lossy(&raw).into_owned();
    let base_hdr = read_xdatcar_header_tracked(&first_comment, &mut reader, &mut raw, &mut pos)?;
    let natom = base_hdr.symbols.len();
    if natom == 0 {
        return None;
    }

    let mut offsets: Vec<u64> = Vec::new();
    let mut truncated_note = None;

    let Some(f0_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) else {
        return None;
    };
    for _ in 0..natom {
        read_line_with_pos(&mut reader, &mut raw, &mut pos)?;
        let al = String::from_utf8_lossy(&raw);
        parse_vec3_f64(&al)?;
    }
    offsets.push(f0_start);

    while let Some(line_start) = read_line_with_pos(&mut reader, &mut raw, &mut pos) {
        let line_s = String::from_utf8_lossy(&raw).into_owned();
        let trimmed = line_s.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_xdatcar_mode_line(&line_s) {
            let mut complete = true;
            for _ in 0..natom {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    complete = false;
                    break;
                }
            }
            if !complete {
                truncated_note = Some(format!(
                    "Stopped XDATCAR indexing after {} frames (truncated frame)",
                    offsets.len()
                ));
                break;
            }
            offsets.push(line_start);
        } else {
            let Some(frame_hdr) = read_xdatcar_header_tracked(&line_s, &mut reader, &mut raw, &mut pos) else {
                break;
            };
            if frame_hdr.symbols.len() != natom {
                truncated_note = Some(format!(
                    "Stopped XDATCAR indexing at frame {} (atom count {} != {natom})",
                    offsets.len() + 1,
                    frame_hdr.symbols.len()
                ));
                break;
            }
            if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                break;
            }
            let mut complete = true;
            for _ in 0..natom {
                if read_line_with_pos(&mut reader, &mut raw, &mut pos).is_none() {
                    complete = false;
                    break;
                }
            }
            if !complete {
                truncated_note = Some(format!(
                    "Stopped XDATCAR indexing after {} frames (truncated frame)",
                    offsets.len()
                ));
                break;
            }
            offsets.push(line_start);
        }
    }

    if offsets.len() < 2 {
        return None;
    }
    let file = reader.into_inner();
    let n_frames = offsets.len();
    let symbols = base_hdr.symbols.clone();
    Some(Trajectory {
        program: Program::Xdatcar,
        kind: CalcKind::Trajectory,
        x_label: "Frame".into(),
        has_energy: false,
        natom,
        symbols,
        dcd_info: None,
        xtc_info: None,
        range: Some(RangeSummary { total_frames: n_frames, start_frame: 1, stop_frame: n_frames, interval: 1 }),
        truncated_note,
        conv: Vec::new(),
        meta: FrameMeta::Uniform { n: n_frames, start: 1, stride: 1 },
        frames: FrameSource::Indexed(TextFrameIndex {
            file,
            kind: TextKind::Xdatcar,
            offsets,
            start_idx: 0,
            interval: 1,
            line_buf: Vec::with_capacity(256),
            xdatcar_hdr: Some(base_hdr),
        }),
        min_energy: 0.0,
        max_energy: 0.0,
        x_min: 1.0,
        x_max: n_frames as f64,
    })
}

impl TextFrameIndex {
    pub(super) fn load_frame(
        &mut self,
        idx: usize,
        natom: usize,
        out: &mut [[f32; 3]],
    ) -> Result<FrameExtras, String> {
        let offset = *self
            .offsets
            .get(idx)
            .ok_or_else(|| format!("Frame index {idx} out of range"))?;
        self.file
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek trajectory frame {idx}: {e}"))?;
        let mut reader = BufReader::new(&mut self.file);
        match self.kind {
            TextKind::Xyz => {
                // Dòng 1: số nguyên tử
                let count_line = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading XYZ frame {idx}"))?;
                let n: usize = count_line
                    .trim()
                    .parse()
                    .map_err(|_| format!("Malformed XYZ atom count at frame {idx}"))?;
                if n != natom {
                    return Err(format!("XYZ frame {idx} atom count {n} != {natom}"));
                }
                // Dòng 2: chú thích (nhãn + Lattice nếu là extended-XYZ)
                let comment = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading XYZ comment at frame {idx}"))?;
                let cell = parse_extxyz_lattice(&comment);
                let label = {
                    let c = comment.trim();
                    (!c.is_empty()).then(|| c.to_string())
                };
                for (k, slot) in out.iter_mut().enumerate() {
                    let line = read_lossy_line(&mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Truncated XYZ frame {idx} at atom {k}"))?;
                    let mut it = line.split_whitespace();
                    let (Some(_s), Some(x), Some(y), Some(z)) = (it.next(), it.next(), it.next(), it.next()) else {
                        return Err(format!("Malformed XYZ atom line at frame {idx}, atom {k}"));
                    };
                    let (Ok(px), Ok(py), Ok(pz)) = (x.parse::<f32>(), y.parse::<f32>(), z.parse::<f32>()) else {
                        return Err(format!("Invalid XYZ float at frame {idx}, atom {k}"));
                    };
                    *slot = [px, py, pz];
                }
                Ok(FrameExtras { cell, label })
            }
            TextKind::Pdb => {
                let mut count = 0usize;
                let mut label: Option<String> = None;
                let mut cell: Option<[f64; 6]> = None;
                while let Some(l) = read_lossy_line(&mut reader, &mut self.line_buf) {
                    let trimmed = l.trim();
                    if l.starts_with("ENDMDL") || (trimmed == "END" && count > 0) {
                        break;
                    }
                    if l.starts_with("MODEL") && count == 0 && label.is_none() {
                        let rest = trimmed.trim_start_matches("MODEL").trim();
                        if !rest.is_empty() {
                            label = Some(format!("Model {rest}"));
                        }
                        continue;
                    }
                    if l.starts_with("REMARK") && count == 0 && label.is_none() {
                        let rest = trimmed.trim_start_matches("REMARK").trim();
                        if let Some(step_part) = rest.split(',').next() {
                            if step_part.starts_with("Step") {
                                label = Some(step_part.trim().to_string());
                            }
                        }
                        continue;
                    }
                    if l.starts_with("CRYST1") && cell.is_none() {
                        cell = parse_cryst1(&l);
                        continue;
                    }
                    if !pdb_line_is_atom(l.as_bytes()) {
                        continue;
                    }
                    let (Some(xs), Some(ys), Some(zs)) = (l.get(30..38), l.get(38..46), l.get(46..54)) else {
                        continue;
                    };
                    let (Ok(x), Ok(y), Ok(z)) = (xs.trim().parse::<f32>(), ys.trim().parse::<f32>(), zs.trim().parse::<f32>()) else {
                        continue;
                    };
                    if count < natom {
                        out[count] = [x, y, z];
                        count += 1;
                    }
                }
                if count != natom {
                    return Err(format!("PDB frame {idx} atom count {count} != {natom}"));
                }
                Ok(FrameExtras { cell, label })
            }
            TextKind::Gro => {
                let title = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading GRO title at frame {idx}"))?;
                let label = {
                    let t = title.trim();
                    (!t.is_empty()).then(|| t.to_string())
                };
                let count_line = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading GRO atom count at frame {idx}"))?;
                let n: usize = count_line
                    .trim()
                    .parse()
                    .map_err(|_| format!("Malformed GRO atom count at frame {idx}"))?;
                if n != natom {
                    return Err(format!("GRO frame {idx} atom count {n} != {natom}"));
                }
                for (k, slot) in out.iter_mut().enumerate() {
                    let line = read_lossy_line(&mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Truncated GRO frame {idx} at atom {k}"))?;
                    *slot = parse_gro_coords(&line)
                        .ok_or_else(|| format!("Malformed GRO coordinates at frame {idx}, atom {k}"))?;
                }
                let cell = read_lossy_line(&mut reader, &mut self.line_buf)
                    .and_then(|box_line| parse_gro_box(&box_line));
                Ok(FrameExtras { cell, label })
            }
            TextKind::Xdatcar => {
                let first = read_lossy_line(&mut reader, &mut self.line_buf)
                    .ok_or_else(|| format!("Unexpected EOF reading XDATCAR frame {idx}"))?;
                let (frame_hdr_owned, mode_line) = if is_xdatcar_mode_line(&first) || first.trim().is_empty() {
                    (None, first)
                } else {
                    let hdr = parse_poscar_header_with_comment(&first, &mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Malformed XDATCAR header at frame {idx}"))?;
                    let mode = read_lossy_line(&mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Unexpected EOF reading XDATCAR mode line at frame {idx}"))?;
                    (Some(hdr), mode)
                };
                let hdr = frame_hdr_owned
                    .as_ref()
                    .or(self.xdatcar_hdr.as_ref())
                    .ok_or_else(|| "Missing XDATCAR lattice header".to_string())?;
                if hdr.symbols.len() != natom {
                    return Err(format!("XDATCAR frame {idx} atom count {} != {natom}", hdr.symbols.len()));
                }
                let direct = !matches!(mode_line.trim_start().chars().next(), Some('c' | 'C' | 'k' | 'K'));
                let label = parse_xdatcar_config_label(&mode_line);
                for (k, slot) in out.iter_mut().enumerate() {
                    let line = read_lossy_line(&mut reader, &mut self.line_buf)
                        .ok_or_else(|| format!("Truncated XDATCAR frame {idx} at atom {k}"))?;
                    let v = parse_vec3_f64(&line)
                        .ok_or_else(|| format!("Malformed XDATCAR coordinates at frame {idx}, atom {k}"))?;
                    *slot = poscar_coord_to_canon(hdr, v, direct)
                        .ok_or_else(|| format!("Invalid XDATCAR coordinate transform at frame {idx}, atom {k}"))?;
                }
                Ok(FrameExtras { cell: Some(hdr.cell), label })
            }
        }
    }
}

