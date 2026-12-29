use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::{Cursor, Read};
use std::path::Path;
use std::sync::OnceLock;

use flate2::read::ZlibDecoder;
use regex::{Captures, Regex};
use sbup_api::{ApiError, DocumentExtractor};
use thiserror::Error;
use zip::ZipArchive;

const DEFAULT_MAX_FILE_BYTES: u64 = 8 * 1024 * 1024;
const DEFAULT_MAX_CHUNK_CHARS: usize = 900;
const DEFAULT_OVERLAP_CHARS: usize = 150;
const DEFAULT_MIN_CHUNK_CHARS: usize = 40;

const TEXT_EXTENSIONS: &[&str] = &[
    "txt", "md", "csv", "json", "log", "eml", "py", "rs", "toml", "yaml", "yml", "xml", "html",
    "htm",
];
const OFFICE_EXTENSIONS: &[&str] = &["docx", "xlsx", "pptx"];
const PDF_EXTENSIONS: &[&str] = &["pdf"];

const PRESERVE_HYPHEN_PREFIXES: &[&str] = &[
    "anti", "co", "cross", "ex", "extra", "high", "inter", "long", "low", "mid", "multi", "non",
    "post", "pre", "re", "self", "semi", "short", "sub", "well",
];

#[derive(Debug, Error)]
pub enum ExtractError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("zip error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("unsupported extension: {0}")]
    Unsupported(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtractedDocument {
    pub rel_path: String,
    pub title: String,
    pub source_type: String,
    pub raw_text: String,
    pub cleaned_text: String,
    pub raw_bytes: u64,
    pub clean_bytes: u64,
    pub content_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DocumentChunk {
    pub doc_id: String,
    pub chunk_index: usize,
    pub title: String,
    pub heading_path: String,
    pub text: String,
    pub char_count: usize,
}

struct CleanerRegexes {
    mime_header: Regex,
    forward_divider: Regex,
    inline_envelope: Regex,
    dehyphenate: Regex,
    standalone_page: Regex,
    digit: Regex,
    table_border: Regex,
    trailing_space: Regex,
    excess_blank: Regex,
    md_heading: Regex,
    numbered_heading: Regex,
    all_caps_heading: Regex,
}

fn regexes() -> &'static CleanerRegexes {
    static RE: OnceLock<CleanerRegexes> = OnceLock::new();
    RE.get_or_init(|| CleanerRegexes {
        mime_header: Regex::new(
            r"(?i)^(?:message-id|mime-version|content-type|content-transfer-encoding|x-from|x-to|x-cc|x-bcc|x-folder|x-origin|x-filename|return-path|received|dkim-signature):[ \t]*.*$",
        )
        .expect("mime_header"),
        forward_divider: Regex::new(
            r"(?i)^[ \t]*(?:-{2,}[ \t]*forwarded by.*|\d{1,2}:\d{2}(?::\d{2})?[ \t]*(?:am|pm)?[ \t]*-{3,}|-{2,}[ \t]*original message[ \t]*-{2,}|begin forwarded message:|on[ \t]+.+wrote:)[ \t]*$",
        )
        .expect("forward_divider"),
        inline_envelope: Regex::new(
            r"(?i)^[ \t]*(?:(?:to|cc|bcc|from|sent|date|subject):[ \t]*.*|please respond to[ \t]+.*|-[ \t]*winmail\.dat[ \t]*)$",
        )
        .expect("inline_envelope"),
        dehyphenate: Regex::new(r"([A-Za-z]{2,})-\r?\n[ \t]*([a-z]{2,})").expect("dehyphenate"),
        standalone_page: Regex::new(
            r"(?i)^[ \t]*(?:page[ \t]+[0-9]+(?:[ \t]+of[ \t]+[0-9]+)?|[-–—]?[ \t]*[0-9]{1,4}[ \t]*[-–—]?)[ \t]*$",
        )
        .expect("standalone_page"),
        digit: Regex::new(r"[0-9]+").expect("digit"),
        table_border: Regex::new(r"^[ \t]*[+|─━═┌┐└┘├┤┬┴┼╔╗╚╝╠╣╦╩╬\-=]{3,}[ \t]*$")
            .expect("table_border"),
        trailing_space: Regex::new(r"(?m)[ \t]+$").expect("trailing_space"),
        excess_blank: Regex::new(r"\n{3,}").expect("excess_blank"),
        md_heading: Regex::new(r"^(#{1,4})[ \t]+(.+?)[ \t]*$").expect("md_heading"),
        numbered_heading: Regex::new(
            r"^(?:(?:NOTE|Note|ITEM|Item|SECTION|Section)[ \t]+\d+[A-Za-z]?(?:[ \t]*[-–—.:][ \t]*.*)?|(?:\(\s*\d+\s*\)|\d+\.\d+(?:\.\d+)?[.)]?|\d+[.)])[ \t]+[A-Z][^\n]{1,88})$",
        )
        .expect("numbered_heading"),
        all_caps_heading: Regex::new(r"^[A-Z][A-Z0-9 &/,\-'()]{2,78}:?$")
            .expect("all_caps_heading"),
    })
}

pub fn normalize_ext(ext: &str) -> String {
    ext.trim().trim_start_matches('.').to_ascii_lowercase()
}

pub fn is_extractable_extension(ext: &str) -> bool {
    let clean = normalize_ext(ext);
    TEXT_EXTENSIONS.contains(&clean.as_str())
        || OFFICE_EXTENSIONS.contains(&clean.as_str())
        || PDF_EXTENSIONS.contains(&clean.as_str())
}

fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn header_footer_key(line: &str) -> String {
    let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
    regexes().digit.replace_all(&collapsed, "#").to_lowercase()
}

fn strip_repeated_headers_footers(pages: &[String]) -> Vec<String> {
    if pages.is_empty() {
        return Vec::new();
    }
    let norm_pages: Vec<String> = pages.iter().map(|p| normalize_newlines(p)).collect();
    if norm_pages.len() < 2 {
        return norm_pages;
    }

    let page_lines: Vec<Vec<&str>> = norm_pages.iter().map(|p| p.split('\n').collect()).collect();
    let mut top_counts: HashMap<String, usize> = HashMap::new();
    let mut bottom_counts: HashMap<String, usize> = HashMap::new();

    for lines in &page_lines {
        let non_empty: Vec<&str> = lines
            .iter()
            .map(|l| l.trim())
            .filter(|l| !l.is_empty())
            .collect();
        let mut seen_top = HashSet::new();
        for &ln in non_empty.iter().take(2) {
            if ln.chars().count() <= 120 {
                seen_top.insert(header_footer_key(ln));
            }
        }
        for key in seen_top {
            *top_counts.entry(key).or_insert(0) += 1;
        }
        let mut seen_bottom = HashSet::new();
        let b_start = non_empty.len().saturating_sub(2);
        for &ln in &non_empty[b_start..] {
            if ln.chars().count() <= 120 {
                seen_bottom.insert(header_footer_key(ln));
            }
        }
        for key in seen_bottom {
            *bottom_counts.entry(key).or_insert(0) += 1;
        }
    }

    let min_hits = ((page_lines.len() as f64) * 0.5).ceil().max(2.0) as usize;
    let repeated_top: HashSet<String> = top_counts
        .into_iter()
        .filter_map(|(k, c)| (c >= min_hits).then_some(k))
        .collect();
    let repeated_bottom: HashSet<String> = bottom_counts
        .into_iter()
        .filter_map(|(k, c)| (c >= min_hits).then_some(k))
        .collect();

    let re = regexes();
    let mut cleaned_pages = Vec::with_capacity(page_lines.len());
    for lines in page_lines {
        let non_empty_idx: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, l)| (!l.trim().is_empty()).then_some(i))
            .collect();
        let top_zone: HashSet<usize> = non_empty_idx.iter().take(2).copied().collect();
        let b_start = non_empty_idx.len().saturating_sub(2);
        let bottom_zone: HashSet<usize> = non_empty_idx[b_start..].iter().copied().collect();

        let mut kept = Vec::with_capacity(lines.len());
        for (idx, ln) in lines.into_iter().enumerate() {
            let stripped = ln.trim();
            if stripped.is_empty() {
                kept.push("");
                continue;
            }
            if re.standalone_page.is_match(stripped) {
                continue;
            }
            let key = header_footer_key(stripped);
            if top_zone.contains(&idx) && repeated_top.contains(&key) {
                continue;
            }
            if bottom_zone.contains(&idx) && repeated_bottom.contains(&key) {
                continue;
            }
            kept.push(ln);
        }
        cleaned_pages.push(kept.join("\n"));
    }
    cleaned_pages
}

pub fn sanitize_document_text(raw_text: &str, pages: Option<&[String]>) -> String {
    let re = regexes();
    let base = match pages {
        Some(p) if !p.is_empty() => strip_repeated_headers_footers(p).join("\n\n"),
        _ => normalize_newlines(raw_text),
    };
    let dehyph = re
        .dehyphenate
        .replace_all(&base, |caps: &Captures| {
            let prefix = &caps[1];
            let suffix = &caps[2];
            if PRESERVE_HYPHEN_PREFIXES.contains(&prefix.to_ascii_lowercase().as_str()) {
                format!("{prefix}-{suffix}")
            } else {
                format!("{prefix}{suffix}")
            }
        })
        .into_owned();

    let mut kept: Vec<&str> = Vec::new();
    let mut in_header_block = true;
    for raw_line in dehyph.split('\n') {
        let stripped = raw_line.trim();
        if stripped.is_empty() {
            in_header_block = false;
            kept.push("");
            continue;
        }
        if in_header_block && re.mime_header.is_match(stripped) {
            continue;
        }
        in_header_block = false;
        if re.forward_divider.is_match(stripped) {
            continue;
        }
        if re.table_border.is_match(stripped) {
            continue;
        }
        if re.standalone_page.is_match(stripped) {
            continue;
        }
        if re.inline_envelope.is_match(stripped) && kept.len() > 6 {
            continue;
        }
        kept.push(raw_line);
    }

    let joined = kept.join("\n");
    let no_trailing = re.trailing_space.replace_all(&joined, "");
    let collapsed = re
        .excess_blank
        .replace_all(&no_trailing, "\n\n")
        .trim()
        .to_string();
    if collapsed.is_empty() {
        normalize_newlines(raw_text).trim().to_string()
    } else {
        collapsed
    }
}

fn unescape_xml(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let bytes = raw.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(rel_end) = raw[i..].find(';') {
                let entity = &raw[i + 1..i + rel_end];
                let decoded = match entity {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if entity.starts_with('#') => {
                        entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += rel_end + 1;
                    continue;
                }
            }
        }
        let ch = raw[i..].chars().next().unwrap_or(' ');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_xml_paragraphs(xml: &str, paragraph_local: &str, text_local: &str) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut cur_para = String::new();
    let mut in_para = false;
    let mut in_text = false;

    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(end_rel) = xml[i..].find('>') else {
                break;
            };
            let tag_inner = xml[i + 1..i + end_rel].trim();
            i += end_rel + 1;
            if tag_inner.is_empty()
                || tag_inner.starts_with('?')
                || tag_inner.starts_with('!')
            {
                continue;
            }
            let is_closing = tag_inner.starts_with('/');
            let is_self_closing = tag_inner.ends_with('/');
            let name_raw = tag_inner
                .trim_start_matches('/')
                .trim_end_matches('/')
                .split_whitespace()
                .next()
                .unwrap_or("");
            let local = name_raw.rsplit(':').next().unwrap_or(name_raw);

            if local == paragraph_local {
                if is_closing {
                    let trimmed = cur_para.trim().to_string();
                    if !trimmed.is_empty() {
                        paragraphs.push(trimmed);
                    }
                    cur_para.clear();
                    in_para = false;
                    in_text = false;
                } else if !is_self_closing {
                    cur_para.clear();
                    in_para = true;
                }
            } else if local == text_local && in_para {
                if is_closing {
                    in_text = false;
                } else if !is_self_closing {
                    in_text = true;
                }
            } else if local == "tab" && in_para {
                cur_para.push(' ');
            } else if local == "br" && in_para {
                cur_para.push('\n');
            }
        } else {
            let next_tag = xml[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
            if in_para && in_text {
                cur_para.push_str(&unescape_xml(&xml[i..next_tag]));
            }
            i = next_tag;
        }
    }
    paragraphs
}

fn extract_docx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut xml = String::new();
    match archive.by_name("word/document.xml") {
        Ok(mut entry) => {
            entry.read_to_string(&mut xml)?;
        }
        Err(_) => return Ok(String::new()),
    }
    Ok(extract_xml_paragraphs(&xml, "p", "t").join("\n"))
}

fn extract_xlsx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut xml = String::new();
    match archive.by_name("xl/sharedStrings.xml") {
        Ok(mut entry) => {
            entry.read_to_string(&mut xml)?;
        }
        Err(_) => return Ok(String::new()),
    }
    Ok(extract_xml_paragraphs(&xml, "si", "t").join("\n"))
}

fn extract_pptx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut slide_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            (name.starts_with("ppt/slides/slide") && name.ends_with(".xml")).then_some(name)
        })
        .collect();
    slide_names.sort();
    let mut slides = Vec::new();
    for name in slide_names.into_iter().take(40) {
        if let Ok(mut entry) = archive.by_name(&name) {
            let mut xml = String::new();
            if entry.read_to_string(&mut xml).is_ok() {
                let paras = extract_xml_paragraphs(&xml, "p", "t");
                if !paras.is_empty() {
                    slides.push(paras.join("\n"));
                }
            }
        }
    }
    Ok(slides.join("\n\n"))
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

fn decode_pdf_hex_string(bytes: &[u8], start: usize) -> (String, usize) {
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

fn parse_pdf_content_stream(stream: &[u8]) -> Vec<String> {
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
            let (s, next_i) = decode_pdf_hex_string(stream, i);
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
                    let (s, next_i) = decode_pdf_hex_string(stream, i);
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

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from + needle.len() > haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|pos| from + pos)
}

fn extract_pdf_bytes(bytes: &[u8]) -> (String, Vec<String>) {
    let mut pages = Vec::new();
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
            let mut dec = ZlibDecoder::new(raw_stream).take(2 * 1024 * 1024);
            let mut out = Vec::new();
            if dec.read_to_end(&mut out).is_ok() {
                out
            } else {
                Vec::new()
            }
        } else if raw_stream.len() <= 2 * 1024 * 1024 {
            raw_stream.to_vec()
        } else {
            Vec::new()
        };

        if !decoded_buf.is_empty() && find_bytes(&decoded_buf, b"BT", 0).is_some() {
            let lines = parse_pdf_content_stream(&decoded_buf);
            if !lines.is_empty() {
                pages.push(lines.join("\n"));
                if pages.len() >= 25 {
                    break;
                }
            }
        }
        pos = end_kw + b"endstream".len();
    }
    let joined = pages.join("\n\n");
    (joined, pages)
}

fn derive_title(cleaned_text: &str, rel_path: &str) -> String {
    for line in cleaned_text.lines() {
        let trimmed = line.trim().trim_start_matches('#').trim();
        if trimmed.chars().count() >= 3 {
            return trimmed.chars().take(120).collect();
        }
    }
    Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_string()
}

pub fn extract_document(
    abs_path: &Path,
    rel_path: &str,
) -> Result<ExtractedDocument, ExtractError> {
    let ext = abs_path
        .extension()
        .and_then(|e| e.to_str())
        .map(normalize_ext)
        .unwrap_or_default();
    let meta = fs::metadata(abs_path)?;
    let raw_bytes = meta.len();

    let (raw_text, pages_opt) = if raw_bytes <= DEFAULT_MAX_FILE_BYTES {
        let bytes = fs::read(abs_path)?;
        if PDF_EXTENSIONS.contains(&ext.as_str()) {
            let (joined, pages) = extract_pdf_bytes(&bytes);
            (joined, (!pages.is_empty()).then_some(pages))
        } else if ext == "docx" {
            (extract_docx_bytes(&bytes).unwrap_or_default(), None)
        } else if ext == "xlsx" {
            (extract_xlsx_bytes(&bytes).unwrap_or_default(), None)
        } else if ext == "pptx" {
            (extract_pptx_bytes(&bytes).unwrap_or_default(), None)
        } else if TEXT_EXTENSIONS.contains(&ext.as_str()) {
            let s = String::from_utf8_lossy(&bytes)
                .trim_start_matches('\u{feff}')
                .to_string();
            (s, None)
        } else {
            (String::new(), None)
        }
    } else {
        (String::new(), None)
    };

    let cleaned_text = sanitize_document_text(&raw_text, pages_opt.as_deref());
    let clean_bytes = cleaned_text.len() as u64;
    let hash_input = if cleaned_text.is_empty() {
        rel_path.as_bytes()
    } else {
        cleaned_text.as_bytes()
    };
    let content_hash = blake3::hash(hash_input).to_hex()[..32].to_string();
    let title = derive_title(&cleaned_text, rel_path);
    let source_type = if ext.is_empty() {
        "unknown".to_string()
    } else {
        ext
    };

    Ok(ExtractedDocument {
        rel_path: rel_path.to_string(),
        title,
        source_type,
        raw_text,
        cleaned_text,
        raw_bytes,
        clean_bytes,
        content_hash,
    })
}

fn detect_heading(line: &str) -> Option<String> {
    let re = regexes();
    let trimmed = line.trim();
    if trimmed.is_empty() || trimmed.len() > 110 {
        return None;
    }
    if let Some(caps) = re.md_heading.captures(trimmed) {
        return Some(caps[2].trim().to_string());
    }
    if re.numbered_heading.is_match(trimmed) {
        return Some(trimmed.to_string());
    }
    if re.all_caps_heading.is_match(trimmed) && trimmed.chars().any(|c| c.is_ascii_alphabetic()) {
        return Some(trimmed.trim_end_matches(':').to_string());
    }
    None
}

fn slice_word_boundary(text: &str, max_chars: usize, overlap_chars: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    if chars.len() <= max_chars {
        return vec![text.trim().to_string()];
    }
    let mut out = Vec::new();
    let mut start = 0usize;
    while start < chars.len() {
        let mut end = (start + max_chars).min(chars.len());
        if end < chars.len() {
            let min_cut = start + (max_chars / 2);
            let mut cut = end;
            while cut > min_cut && !chars[cut - 1].is_whitespace() {
                cut -= 1;
            }
            if cut > min_cut {
                end = cut;
            }
        }
        let piece: String = chars[start..end].iter().collect();
        let trimmed = piece.trim().to_string();
        if !trimmed.is_empty() {
            out.push(trimmed);
        }
        if end >= chars.len() {
            break;
        }
        let mut next_start = end.saturating_sub(overlap_chars);
        if next_start <= start {
            next_start = end;
        } else {
            while next_start < end && !chars[next_start].is_whitespace() {
                next_start += 1;
            }
            while next_start < end && chars[next_start].is_whitespace() {
                next_start += 1;
            }
            if next_start <= start || next_start >= end {
                next_start = end;
            }
        }
        start = next_start;
    }
    out
}

pub fn chunk_document(doc_id: &str, title: &str, cleaned_text: &str) -> Vec<DocumentChunk> {
    if cleaned_text.trim().is_empty() {
        return Vec::new();
    }
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut cur_heading = title.to_string();
    let mut cur_lines: Vec<String> = Vec::new();

    for line in cleaned_text.lines() {
        if let Some(h) = detect_heading(line) {
            if !cur_lines.is_empty() {
                sections.push((cur_heading.clone(), cur_lines.join("\n")));
                cur_lines.clear();
            }
            cur_heading = h;
            cur_lines.push(line.to_string());
        } else {
            cur_lines.push(line.to_string());
        }
    }
    if !cur_lines.is_empty() {
        sections.push((cur_heading, cur_lines.join("\n")));
    }

    let mut raw_chunks = Vec::new();
    for (heading, body) in sections {
        let trimmed = body.trim();
        if trimmed.is_empty() {
            continue;
        }
        for piece in slice_word_boundary(trimmed, DEFAULT_MAX_CHUNK_CHARS, DEFAULT_OVERLAP_CHARS) {
            raw_chunks.push((heading.clone(), piece));
        }
    }

    let filtered: Vec<(String, String)> = if raw_chunks.len() > 1 {
        let kept: Vec<_> = raw_chunks
            .iter()
            .filter(|(_, t)| t.chars().count() >= DEFAULT_MIN_CHUNK_CHARS)
            .cloned()
            .collect();
        if kept.is_empty() { raw_chunks } else { kept }
    } else {
        raw_chunks
    };

    filtered
        .into_iter()
        .enumerate()
        .map(|(idx, (heading_path, text))| DocumentChunk {
            doc_id: doc_id.to_string(),
            chunk_index: idx,
            title: title.to_string(),
            heading_path,
            char_count: text.chars().count(),
            text,
        })
        .collect()
}

pub struct BaselineExtractor;

impl DocumentExtractor for BaselineExtractor {
    fn supports_extension(&self, ext: &str) -> bool {
        is_extractable_extension(ext)
    }

    fn extract_text(&self, path: &Path) -> Result<String, ApiError> {
        let rel = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("document");
        let doc = extract_document(path, rel).map_err(|e| ApiError::Extractor(e.to_string()))?;
        Ok(doc.cleaned_text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use zip::write::SimpleFileOptions;

    #[test]
    fn forwarded_wrapper_preserves_contract_body() {
        let raw = "Message-ID: <abc-99@corp.local>\n\
                   MIME-Version: 1.0\n\
                   -----Original Message-----\n\
                   From: Procurement Desk\n\
                   Subject: Fwd: Contract\n\n\
                   MASTER VENDOR SERVICE AGREEMENT\n\
                   Party A: Meridian Office Systems Corp\n";
        let cleaned = sanitize_document_text(raw, None);
        assert!(cleaned.contains("MASTER VENDOR SERVICE AGREEMENT"));
        assert!(!cleaned.contains("Message-ID:"));
        assert!(!cleaned.contains("-----Original Message-----"));
    }

    #[test]
    fn docx_extractor_reads_xml_paragraphs_and_closes_handle() {
        let dir = tempfile::tempdir().expect("tempdir");
        let docx_path = dir.path().join("memo.docx");
        let file = fs::File::create(&docx_path).expect("create");
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        zw.start_file("word/document.xml", opts).expect("start");
        zw.write_all(
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello &amp; Welcome</w:t></w:r></w:p><w:p><w:r><w:t>Second paragraph</w:t></w:r></w:p></w:body></w:document>"#,
        )
        .expect("write");
        zw.finish().expect("finish");

        let doc = extract_document(&docx_path, "memo.docx").expect("extract");
        assert!(doc.cleaned_text.contains("Hello & Welcome"));
        assert!(doc.cleaned_text.contains("Second paragraph"));
    }

    #[test]
    fn pdf_extractor_reads_flatedecode_text_stream() {
        let dir = tempfile::tempdir().expect("tempdir");
        let pdf_path = dir.path().join("invoice.pdf");
        let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        enc.write_all(b"BT /F1 12 Tf 50 750 Td (INVOICE Northstar 8841) Tj ET")
            .expect("encode");
        let compressed = enc.finish().expect("finish");

        let mut pdf = Vec::new();
        pdf.extend_from_slice(b"%PDF-1.4\n1 0 obj\n<< /Filter /FlateDecode /Length ");
        pdf.extend_from_slice(compressed.len().to_string().as_bytes());
        pdf.extend_from_slice(b" >>\nstream\n");
        pdf.extend_from_slice(&compressed);
        pdf.extend_from_slice(b"\nendstream\nendobj\n%%EOF\n");
        fs::write(&pdf_path, pdf).expect("write pdf");

        let doc = extract_document(&pdf_path, "invoice.pdf").expect("extract");
        assert!(doc.cleaned_text.contains("INVOICE Northstar 8841"));
    }

    #[test]
    fn pdf_parser_never_stalls_on_stray_parens_or_image_streams() {
        let hostile = b"%PDF-1.4\n1 0 obj\n<< /Subtype /Image /Filter /DCTDecode /Length 8 >>\nstream\n))))BT((\nendstream\nendobj\n2 0 obj\n<< /Length 42 >>\nstream\n))) BT /F1 10 Tf (Safe Text) Tj ))) ET\nendstream\nendobj\n%%EOF\n";
        let (joined, pages) = extract_pdf_bytes(hostile);
        assert_eq!(pages.len(), 1);
        assert!(joined.contains("Safe Text"));
    }
}
