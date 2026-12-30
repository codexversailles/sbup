use std::collections::HashMap;
use std::io::Read;

use flate2::read::ZlibDecoder;

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|pos| from + pos)
}

fn decode_hex_token(tok: &str) -> Option<Vec<u8>> {
    let hex: Vec<u8> = tok
        .bytes()
        .filter(|b| b.is_ascii_hexdigit())
        .collect();
    if hex.is_empty() || hex.len() % 2 != 0 {
        return None;
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    for pair in hex.chunks_exact(2) {
        let s = std::str::from_utf8(pair).ok()?;
        out.push(u8::from_str_radix(s, 16).ok()?);
    }
    Some(out)
}

fn bytes_to_unicode_string(raw: &[u8]) -> Option<String> {
    if raw.len() >= 2 && raw.len() % 2 == 0 {
        let units: Vec<u16> = raw
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        let s = String::from_utf16_lossy(&units);
        if !s.is_empty() {
            return Some(s);
        }
    } else if raw.len() == 1 {
        let ch = raw[0] as char;
        if !ch.is_control() || ch == '\t' || ch == '\n' {
            return Some(ch.to_string());
        }
    }
    None
}

fn parse_cmap_stream(stream: &[u8], cmap_2b: &mut HashMap<u16, String>, cmap_1b: &mut HashMap<u8, String>) {
    let text = String::from_utf8_lossy(stream);
    let mut mode = 0u8;
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.ends_with("beginbfchar") {
            mode = 1;
            continue;
        }
        if line.ends_with("endbfchar") || line.ends_with("endbfrange") {
            mode = 0;
            continue;
        }
        if line.ends_with("beginbfrange") {
            mode = 2;
            continue;
        }
        if mode == 0 {
            continue;
        }
        let mut hex_tokens: Vec<&str> = Vec::new();
        let mut idx = 0usize;
        while let Some(rel_s) = line[idx..].find('<') {
            let s = idx + rel_s + 1;
            let Some(rel_e) = line[s..].find('>') else {
                break;
            };
            hex_tokens.push(&line[s..s + rel_e]);
            idx = s + rel_e + 1;
        }
        if mode == 1 && hex_tokens.len() >= 2 {
            let (Some(src), Some(dst)) = (decode_hex_token(hex_tokens[0]), decode_hex_token(hex_tokens[1])) else {
                continue;
            };
            let Some(decoded) = bytes_to_unicode_string(&dst) else {
                continue;
            };
            if src.len() == 2 {
                cmap_2b.insert(u16::from_be_bytes([src[0], src[1]]), decoded);
            } else if src.len() == 1 {
                cmap_1b.insert(src[0], decoded);
            }
        } else if mode == 2 && hex_tokens.len() >= 3 {
            let (Some(lo_b), Some(hi_b)) = (decode_hex_token(hex_tokens[0]), decode_hex_token(hex_tokens[1])) else {
                continue;
            };
            if lo_b.len() != hi_b.len() {
                continue;
            }
            let is_array = line.contains('[');
            if is_array {
                if lo_b.len() == 2 {
                    let lo = u16::from_be_bytes([lo_b[0], lo_b[1]]);
                    let hi = u16::from_be_bytes([hi_b[0], hi_b[1]]);
                    for (offset, dst_tok) in hex_tokens[2..].iter().enumerate() {
                        let code = lo.saturating_add(offset as u16);
                        if code > hi {
                            break;
                        }
                        if let Some(dst) = decode_hex_token(dst_tok).and_then(|b| bytes_to_unicode_string(&b)) {
                            cmap_2b.insert(code, dst);
                        }
                    }
                }
            } else if let Some(dst_start) = decode_hex_token(hex_tokens[2]) {
                if lo_b.len() == 2 && dst_start.len() == 2 {
                    let lo = u16::from_be_bytes([lo_b[0], lo_b[1]]);
                    let hi = u16::from_be_bytes([hi_b[0], hi_b[1]]);
                    let base = u16::from_be_bytes([dst_start[0], dst_start[1]]);
                    let span = hi.saturating_sub(lo).min(512);
                    for off in 0..=span {
                        let uni = base.saturating_add(off) as u32;
                        if let Some(ch) = char::from_u32(uni) {
                            cmap_2b.insert(lo + off, ch.to_string());
                        }
                    }
                } else if lo_b.len() == 1 && dst_start.len() == 2 {
                    let lo = lo_b[0];
                    let hi = hi_b[0];
                    let base = u16::from_be_bytes([dst_start[0], dst_start[1]]);
                    for code in lo..=hi {
                        let uni = base.saturating_add((code - lo) as u16) as u32;
                        if let Some(ch) = char::from_u32(uni) {
                            cmap_1b.insert(code, ch.to_string());
                        }
                    }
                }
            }
        }
    }
}

fn decode_pdf_literal_string(bytes: &[u8], start: usize) -> (String, usize) {
    let mut out = Vec::new();
    let mut i = start + 1;
    let mut depth = 1usize;
    while i < bytes.len() && depth > 0 {
        let b = bytes[i];
        if b == b'\\' && i + 1 < bytes.len() {
            i += 1;
            match bytes[i] {
                b'n' => out.push(b'\n'),
                b'r' => out.push(b'\r'),
                b't' => out.push(b'\t'),
                b'b' => out.push(0x08),
                b'f' => out.push(0x0c),
                b'(' => out.push(b'('),
                b')' => out.push(b')'),
                b'\\' => out.push(b'\\'),
                b'\r' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'\n' {
                        i += 1;
                    }
                }
                b'\n' => {}
                d if (b'0'..=b'7').contains(&d) => {
                    let mut val = (d - b'0') as u32;
                    for _ in 0..2 {
                        if i + 1 < bytes.len() && (b'0'..=b'7').contains(&bytes[i + 1]) {
                            i += 1;
                            val = val * 8 + (bytes[i] - b'0') as u32;
                        } else {
                            break;
                        }
                    }
                    out.push((val & 0xff) as u8);
                }
                other => out.push(other),
            }
            i += 1;
        } else if b == b'(' {
            depth += 1;
            out.push(b);
            i += 1;
        } else if b == b')' {
            depth -= 1;
            if depth > 0 {
                out.push(b);
            }
            i += 1;
        } else {
            out.push(b);
            i += 1;
        }
    }
    let decoded = if out.len() >= 2 && out[0] == 0xfe && out[1] == 0xff {
        let units: Vec<u16> = out[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        out.into_iter().map(|b| b as char).collect()
    };
    (decoded, i)
}

fn decode_pdf_hex_string(
    bytes: &[u8],
    start: usize,
    cmap_2b: &HashMap<u16, String>,
    cmap_1b: &HashMap<u8, String>,
) -> (String, usize) {
    let mut hex = Vec::new();
    let mut i = start + 1;
    while i < bytes.len() && bytes[i] != b'>' {
        let b = bytes[i];
        if b.is_ascii_hexdigit() {
            hex.push(b);
        }
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'>' {
        i += 1;
    }
    if hex.len() % 2 == 1 {
        hex.push(b'0');
    }
    let mut raw = Vec::with_capacity(hex.len() / 2);
    for pair in hex.chunks_exact(2) {
        let s = std::str::from_utf8(pair).unwrap_or("20");
        if let Ok(v) = u8::from_str_radix(s, 16) {
            raw.push(v);
        }
    }
    if !cmap_2b.is_empty() && raw.len() >= 2 && raw.len() % 2 == 0 {
        let mut mapped = String::new();
        let mut hits = 0usize;
        let total = raw.len() / 2;
        for pair in raw.chunks_exact(2) {
            let code = u16::from_be_bytes([pair[0], pair[1]]);
            if let Some(s) = cmap_2b.get(&code) {
                mapped.push_str(s);
                hits += 1;
            } else if pair[0] == 0 && (0x20..=0x7e).contains(&pair[1]) {
                mapped.push(pair[1] as char);
            }
        }
        if hits * 2 >= total && !mapped.is_empty() {
            return (mapped, i);
        }
    }
    if !cmap_1b.is_empty() && !raw.is_empty() {
        let mut mapped = String::new();
        let mut hits = 0usize;
        for &b in &raw {
            if let Some(s) = cmap_1b.get(&b) {
                mapped.push_str(s);
                hits += 1;
            } else if (0x20..=0x7e).contains(&b) {
                mapped.push(b as char);
            }
        }
        if hits * 2 >= raw.len() && !mapped.is_empty() {
            return (mapped, i);
        }
    }
    let decoded = if raw.len() >= 2 && raw[0] == 0xfe && raw[1] == 0xff {
        let units: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        String::from_utf16_lossy(&units)
    } else {
        raw.into_iter()
            .filter(|&b| b >= 0x20 || b == b'\n' || b == b'\t')
            .map(|b| b as char)
            .collect()
    };
    (decoded, i)
}

fn parse_pdf_content_stream(
    stream: &[u8],
    cmap_2b: &HashMap<u16, String>,
    cmap_1b: &HashMap<u8, String>,
) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    let mut cur_line = String::new();
    let mut in_text_obj = false;
    let mut pending_strings: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i < stream.len() {
        let b = stream[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b == b'%' {
            while i < stream.len() && stream[i] != b'\n' && stream[i] != b'\r' {
                i += 1;
            }
            continue;
        }
        if b == b'(' {
            let (s, next_i) = decode_pdf_literal_string(stream, i);
            if in_text_obj {
                pending_strings.push(s);
            }
            i = next_i;
            continue;
        }
        if b == b'<' {
            if i + 1 < stream.len() && stream[i + 1] == b'<' {
                i += 2;
                continue;
            }
            let (s, next_i) = decode_pdf_hex_string(stream, i, cmap_2b, cmap_1b);
            if in_text_obj {
                pending_strings.push(s);
            }
            i = next_i;
            continue;
        }
        if b == b'[' {
            i += 1;
            let mut arr_text = String::new();
            while i < stream.len() && stream[i] != b']' {
                if stream[i] == b'(' {
                    let (s, next_i) = decode_pdf_literal_string(stream, i);
                    arr_text.push_str(&s);
                    i = next_i;
                } else if stream[i] == b'<' && !(i + 1 < stream.len() && stream[i + 1] == b'<') {
                    let (s, next_i) = decode_pdf_hex_string(stream, i, cmap_2b, cmap_1b);
                    arr_text.push_str(&s);
                    i = next_i;
                } else if stream[i] == b'-' || stream[i].is_ascii_digit() {
                    let start_num = i;
                    i += 1;
                    while i < stream.len()
                        && (stream[i].is_ascii_digit() || stream[i] == b'.')
                    {
                        i += 1;
                    }
                    if let Ok(num_str) = std::str::from_utf8(&stream[start_num..i]) {
                        if let Ok(kern) = num_str.parse::<f32>() {
                            if kern < -180.0 && !arr_text.ends_with(' ') {
                                arr_text.push(' ');
                            }
                        }
                    }
                } else {
                    i += 1;
                }
            }
            if i < stream.len() && stream[i] == b']' {
                i += 1;
            }
            if in_text_obj && !arr_text.is_empty() {
                pending_strings.push(arr_text);
            }
            continue;
        }
        if matches!(b, b'/' | b'>' | b']' | b')') {
            i += 1;
            continue;
        }
        let start_tok = i;
        while i < stream.len()
            && !stream[i].is_ascii_whitespace()
            && !matches!(stream[i], b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'/' | b'%')
        {
            i += 1;
        }
        if i == start_tok {
            i += 1;
            continue;
        }
        let tok = &stream[start_tok..i];
        match tok {
            b"BT" => {
                in_text_obj = true;
                pending_strings.clear();
            }
            b"ET" => {
                let trimmed = cur_line.trim().to_string();
                if !trimmed.is_empty() {
                    lines.push(trimmed);
                }
                cur_line.clear();
                pending_strings.clear();
                in_text_obj = false;
            }
            b"Tj" | b"TJ" => {
                if in_text_obj {
                    for s in pending_strings.drain(..) {
                        cur_line.push_str(&s);
                    }
                }
            }
            b"'" | b"\"" => {
                if in_text_obj {
                    let trimmed = cur_line.trim().to_string();
                    if !trimmed.is_empty() {
                        lines.push(trimmed);
                    }
                    cur_line.clear();
                    for s in pending_strings.drain(..) {
                        cur_line.push_str(&s);
                    }
                }
            }
            b"T*" | b"Td" | b"TD" | b"Tm" => {
                if in_text_obj {
                    let trimmed = cur_line.trim().to_string();
                    if !trimmed.is_empty() {
                        lines.push(trimmed);
                    }
                    cur_line.clear();
                }
                pending_strings.clear();
            }
            _ => {}
        }
    }
    let tail = cur_line.trim().to_string();
    if !tail.is_empty() {
        lines.push(tail);
    }
    lines
}

pub fn extract_pdf_bytes(bytes: &[u8]) -> (String, Vec<String>) {
    let mut decoded_streams: Vec<Vec<u8>> = Vec::new();
    let mut cmap_2b: HashMap<u16, String> = HashMap::new();
    let mut cmap_1b: HashMap<u8, String> = HashMap::new();

    let mut pos = 0usize;
    while let Some(stream_kw) = find_bytes(bytes, b"stream", pos) {
        let search_floor = stream_kw.saturating_sub(512);
        let dict_start = bytes[search_floor..stream_kw]
            .windows(2)
            .rposition(|w| w == b"<<")
            .map(|rel| search_floor + rel)
            .unwrap_or(search_floor);
        let dict_slice = &bytes[dict_start..stream_kw];
        let is_binary_media = find_bytes(dict_slice, b"/Image", 0).is_some()
            || find_bytes(dict_slice, b"DCTDecode", 0).is_some()
            || find_bytes(dict_slice, b"JPXDecode", 0).is_some()
            || find_bytes(dict_slice, b"JBIG2Decode", 0).is_some()
            || find_bytes(dict_slice, b"CCITTFaxDecode", 0).is_some();
        let is_flate = find_bytes(dict_slice, b"FlateDecode", 0).is_some();

        let mut data_start = stream_kw + b"stream".len();
        if data_start < bytes.len() && bytes[data_start] == b'\r' {
            data_start += 1;
        }
        if data_start < bytes.len() && bytes[data_start] == b'\n' {
            data_start += 1;
        }
        let Some(end_kw) = find_bytes(bytes, b"endstream", data_start) else {
            break;
        };
        if is_binary_media {
            pos = end_kw + b"endstream".len();
            continue;
        }
        let mut data_end = end_kw;
        while data_end > data_start
            && (bytes[data_end - 1] == b'\n' || bytes[data_end - 1] == b'\r')
        {
            data_end -= 1;
        }
        let raw_stream = &bytes[data_start..data_end];
        let decoded_buf: Vec<u8> = if is_flate {
            let mut dec = ZlibDecoder::new(raw_stream).take(8 * 1024 * 1024);
            let mut out = Vec::new();
            if dec.read_to_end(&mut out).is_ok() {
                out
            } else {
                Vec::new()
            }
        } else if raw_stream.len() <= 8 * 1024 * 1024 {
            raw_stream.to_vec()
        } else {
            Vec::new()
        };

        if !decoded_buf.is_empty() {
            if find_bytes(&decoded_buf, b"beginbfchar", 0).is_some()
                || find_bytes(&decoded_buf, b"beginbfrange", 0).is_some()
            {
                parse_cmap_stream(&decoded_buf, &mut cmap_2b, &mut cmap_1b);
            } else if find_bytes(&decoded_buf, b"BT", 0).is_some() {
                decoded_streams.push(decoded_buf);
            }
        }
        pos = end_kw + b"endstream".len();
    }

    let mut pages = Vec::new();
    for decoded_buf in decoded_streams {
        let lines = parse_pdf_content_stream(&decoded_buf, &cmap_2b, &cmap_1b);
        if !lines.is_empty() {
            pages.push(lines.join("\n"));
            if pages.len() >= 25 {
                break;
            }
        }
    }
    let joined = pages.join("\n\n");
    (joined, pages)
}

pub fn needs_ocr_fallback(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return true;
    }
    let mut alpha = 0usize;
    let mut total = 0usize;
    let mut control_or_garbled = 0usize;
    let mut nul_or_ctrl = 0usize;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        total += 1;
        if ch.is_alphabetic() {
            alpha += 1;
        } else if ch == '\0' || ch.is_control() || ch == '\u{fffd}' {
            control_or_garbled += 1;
            if ch == '\0' || (ch.is_control() && ch != '\t') {
                nul_or_ctrl += 1;
            }
        }
    }
    if alpha < 40 {
        return true;
    }
    if total > 0 && ((control_or_garbled as f32 / total as f32) > 0.12 || (nul_or_ctrl as f32 / total as f32) > 0.01) {
        return true;
    }
    let non_empty_lines: Vec<&str> = trimmed
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect();
    if non_empty_lines.len() >= 15 {
        let tiny_lines = non_empty_lines
            .iter()
            .filter(|l| l.chars().count() <= 2)
            .count();
        if (tiny_lines as f32 / non_empty_lines.len() as f32) >= 0.25 {
            return true;
        }
    }
    let words: Vec<&str> = trimmed.split_whitespace().collect();
    if words.len() >= 8 {
        let alpha_words = words
            .iter()
            .filter(|w| w.chars().filter(|c| c.is_alphabetic()).count() >= 3)
            .count();
        if (alpha_words as f32 / words.len() as f32) < 0.20 {
            return true;
        }
    }
    false
}
