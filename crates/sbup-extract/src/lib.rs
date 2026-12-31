pub mod media_meta;
pub mod ocr_winrt;
pub mod office;
pub mod pdf;
pub mod summarize;

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use regex::{Captures, Regex};
use sbup_api::{ApiError, DocumentExtractor};
use thiserror::Error;

pub use media_meta::{
    MediaHeaderMeta, MediaHeaderReader, classify_media_kind, human_album_label_for_parent,
    is_bogus_media_date, is_event_video_ext, is_media_lane_candidate_ext, is_photo_or_raw_ext,
    is_raw_photo_ext, is_sidecar_ext, parse_filename_timestamp,
};
pub use ocr_winrt::{WinRtOcrProvider, is_ocr_image_extension, merge_ocr_pages};
pub use office::{
    extract_docx_bytes, extract_docx_embedded_images, extract_pptx_bytes,
    extract_pptx_embedded_images, extract_xlsx_bytes,
};
pub use pdf::{extract_pdf_bytes, needs_ocr_fallback};
pub use summarize::summarize_text;

const DEFAULT_MAX_FILE_BYTES: u64 = 128 * 1024 * 1024;
const DEFAULT_MAX_TEXT_FILE_BYTES: u64 = 4 * 1024 * 1024;
const DEFAULT_MAX_CODE_OR_DATA_BYTES: u64 = 256 * 1024;
const MAX_INDEXED_TEXT_CHARS: usize = 150_000;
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

pub fn is_ocr_candidate_extension(ext: &str) -> bool {
    let clean = normalize_ext(ext);
    is_ocr_image_extension(&clean) || matches!(clean.as_str(), "pdf" | "docx" | "pptx")
}

fn normalize_newlines(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\r' {
            if chars.peek() == Some(&'\n') {
                chars.next();
            }
            out.push('\n');
        } else if ch.is_control() && !matches!(ch, '\n' | '\t') {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    out
}

pub fn decode_safe_text_bytes(bytes: &[u8]) -> Option<String> {
    if bytes.is_empty() {
        return Some(String::new());
    }
    if bytes.starts_with(&[0xFF, 0xFE]) && bytes.len() >= 4 {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let decoded: String = char::decode_utf16(units)
            .map(|r| r.unwrap_or(' '))
            .collect();
        return Some(decoded.trim_start_matches('\u{feff}').to_string());
    }
    if bytes.starts_with(&[0xFE, 0xFF]) && bytes.len() >= 4 {
        let units: Vec<u16> = bytes[2..]
            .chunks_exact(2)
            .map(|c| u16::from_be_bytes([c[0], c[1]]))
            .collect();
        let decoded: String = char::decode_utf16(units)
            .map(|r| r.unwrap_or(' '))
            .collect();
        return Some(decoded.trim_start_matches('\u{feff}').to_string());
    }
    let sample = &bytes[..bytes.len().min(8192)];
    if sample.contains(&0u8) {
        return None;
    }
    let bad_ctrl = sample
        .iter()
        .filter(|&&b| (b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t')) || b == 0x7F)
        .count();
    if sample.len() >= 16 && bad_ctrl * 50 > sample.len() {
        return None;
    }
    Some(
        String::from_utf8_lossy(bytes)
            .trim_start_matches('\u{feff}')
            .to_string(),
    )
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

pub fn derive_title(cleaned_text: &str, rel_path: &str) -> String {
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

pub fn build_extracted_document_from_text(
    rel_path: &str,
    source_type: &str,
    raw_text: String,
    pages_opt: Option<&[String]>,
    raw_bytes: u64,
) -> ExtractedDocument {
    let cleaned_full = sanitize_document_text(&raw_text, pages_opt);
    let cleaned_text = if cleaned_full.chars().count() > MAX_INDEXED_TEXT_CHARS {
        cleaned_full.chars().take(MAX_INDEXED_TEXT_CHARS).collect()
    } else {
        cleaned_full
    };
    let clean_bytes = cleaned_text.len() as u64;
    let hash_input = if cleaned_text.is_empty() {
        rel_path.as_bytes()
    } else {
        cleaned_text.as_bytes()
    };
    let content_hash = blake3::hash(hash_input).to_hex()[..32].to_string();
    let title = derive_title(&cleaned_text, rel_path);
    ExtractedDocument {
        rel_path: rel_path.to_string(),
        title,
        source_type: if source_type.is_empty() {
            "unknown".to_string()
        } else {
            source_type.to_string()
        },
        raw_text,
        cleaned_text,
        raw_bytes,
        clean_bytes,
        content_hash,
    }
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

    let is_code_or_data = matches!(
        ext.as_str(),
        "json" | "log" | "xml" | "html" | "htm" | "py" | "rs" | "toml" | "yaml" | "yml"
    );
    let max_bytes = if is_code_or_data {
        DEFAULT_MAX_CODE_OR_DATA_BYTES
    } else if TEXT_EXTENSIONS.contains(&ext.as_str()) {
        DEFAULT_MAX_TEXT_FILE_BYTES
    } else {
        DEFAULT_MAX_FILE_BYTES
    };

    let (raw_text, pages_opt) = if TEXT_EXTENSIONS.contains(&ext.as_str()) {
        let mut buf = Vec::with_capacity(raw_bytes.min(max_bytes) as usize);
        File::open(abs_path)?.take(max_bytes).read_to_end(&mut buf)?;
        let s = decode_safe_text_bytes(&buf).unwrap_or_default();
        (s, None)
    } else if raw_bytes <= max_bytes {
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
        } else {
            (String::new(), None)
        }
    } else {
        (String::new(), None)
    };

    Ok(build_extracted_document_from_text(
        rel_path,
        &ext,
        raw_text,
        pages_opt.as_deref(),
        raw_bytes,
    ))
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
    use sbup_api::OcrProvider;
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
    fn docx_extractor_reads_headers_tables_and_embedded_media() {
        let dir = tempfile::tempdir().expect("tempdir");
        let docx_path = dir.path().join("memo.docx");
        let file = fs::File::create(&docx_path).expect("create");
        let mut zw = zip::ZipWriter::new(file);
        let opts = SimpleFileOptions::default();
        zw.start_file("word/header1.xml", opts).expect("hdr");
        zw.write_all(
            br#"<w:hdr xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:p><w:r><w:t>OFFICE LETTERHEAD</w:t></w:r></w:p></w:hdr>"#,
        )
        .expect("write hdr");
        zw.start_file("word/document.xml", opts).expect("start");
        zw.write_all(
            br#"<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body><w:p><w:r><w:t>Hello &amp; Welcome</w:t></w:r></w:p><w:tbl><w:tr><w:tc><w:p><w:r><w:t>Item A</w:t></w:r></w:p></w:tc><w:tc><w:p><w:r><w:t>$450.00</w:t></w:r></w:p></w:tc></w:tr></w:tbl></w:body></w:document>"#,
        )
        .expect("write");
        zw.start_file("word/media/image1.png", opts).expect("img");
        zw.write_all(b"\x89PNG\r\n\x1a\nfake").expect("write img");
        zw.finish().expect("finish");

        let doc = extract_document(&docx_path, "memo.docx").expect("extract");
        assert!(doc.cleaned_text.contains("OFFICE LETTERHEAD"));
        assert!(doc.cleaned_text.contains("Hello & Welcome"));
        assert!(doc.cleaned_text.contains("$450.00"));
        let imgs = extract_docx_embedded_images(&fs::read(&docx_path).expect("read"), 4);
        assert_eq!(imgs.len(), 1);
    }

    #[test]
    fn xlsx_and_pptx_extract_sheets_numeric_cells_and_ordered_slides() {
        let dir = tempfile::tempdir().expect("tempdir");

        let xlsx_path = dir.path().join("budget.xlsx");
        let mut zw = zip::ZipWriter::new(fs::File::create(&xlsx_path).expect("xlsx"));
        let opts = SimpleFileOptions::default();
        zw.start_file("xl/workbook.xml", opts).expect("wb");
        zw.write_all(br#"<workbook><sheets><sheet name="Q1 Budget" sheetId="1"/></sheets></workbook>"#)
            .expect("wbw");
        zw.start_file("xl/sharedStrings.xml", opts).expect("ss");
        zw.write_all(br#"<sst><si><t>Office Supplies</t></si></sst>"#)
            .expect("ssw");
        zw.start_file("xl/worksheets/sheet1.xml", opts).expect("s1");
        zw.write_all(br#"<worksheet><sheetData><row><c t="s"><v>0</v></c><c><v>1295.50</v></c><c t="inlineStr"><is><t>Approved</t></is></c></row></sheetData></worksheet>"#)
            .expect("s1w");
        zw.finish().expect("finish xlsx");

        let xdoc = extract_document(&xlsx_path, "budget.xlsx").expect("extract xlsx");
        assert!(xdoc.cleaned_text.contains("Q1 Budget"));
        assert!(xdoc.cleaned_text.contains("Office Supplies"));
        assert!(xdoc.cleaned_text.contains("1295.50"));
        assert!(xdoc.cleaned_text.contains("Approved"));

        let pptx_path = dir.path().join("deck.pptx");
        let mut pz = zip::ZipWriter::new(fs::File::create(&pptx_path).expect("pptx"));
        pz.start_file("ppt/slides/slide10.xml", opts).expect("s10");
        pz.write_all(br#"<p:sld><a:p><a:r><a:t>Slide Ten Conclusion</a:t></a:r></a:p></p:sld>"#)
            .expect("s10w");
        pz.start_file("ppt/slides/slide2.xml", opts).expect("s2");
        pz.write_all(br#"<p:sld><a:p><a:r><a:t>Slide Two Intro</a:t></a:r></a:p></p:sld>"#)
            .expect("s2w");
        pz.start_file("ppt/notesSlides/notesSlide2.xml", opts)
            .expect("n2");
        pz.write_all(br#"<p:notes><a:p><a:r><a:t>Speaker Note Details</a:t></a:r></a:p></p:notes>"#)
            .expect("n2w");
        pz.finish().expect("finish pptx");

        let pdoc = extract_document(&pptx_path, "deck.pptx").expect("extract pptx");
        let idx2 = pdoc.cleaned_text.find("Slide Two Intro").expect("slide 2");
        let idx10 = pdoc
            .cleaned_text
            .find("Slide Ten Conclusion")
            .expect("slide 10");
        assert!(idx2 < idx10);
        assert!(pdoc.cleaned_text.contains("Speaker Note Details"));
    }

    #[test]
    fn pdf_extractor_reads_flatedecode_and_tounicode_cmap() {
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

        let cmap_pdf = b"%PDF-1.4\n1 0 obj\n<< /Length 90 >>\nstream\n2 beginbfchar\n<0001> <0048>\n<0002> <0049>\nendbfchar\nendstream\nendobj\n2 0 obj\n<< /Length 40 >>\nstream\nBT /F1 12 Tf <00010002> Tj ET\nendstream\nendobj\n%%EOF\n";
        let (joined, _) = extract_pdf_bytes(cmap_pdf);
        assert!(joined.contains("HI"));
    }

    #[test]
    fn pdf_parser_never_stalls_on_stray_parens_or_image_streams() {
        let hostile = b"%PDF-1.4\n1 0 obj\n<< /Subtype /Image /Filter /DCTDecode /Length 8 >>\nstream\n))))BT((\nendstream\nendobj\n2 0 obj\n<< /Length 42 >>\nstream\n))) BT /F1 10 Tf (Safe Text) Tj ))) ET\nendstream\nendobj\n%%EOF\n";
        let (joined, pages) = extract_pdf_bytes(hostile);
        assert_eq!(pages.len(), 1);
        assert!(joined.contains("Safe Text"));
    }

    #[test]
    fn extractive_summarizer_returns_verbatim_non_redundant_sentences() {
        let text = "Quarterly Budget Review for Northstar Operations in 2025. \
                    The finance team approved $48,500.00 in server upgrades and backup storage on 2025-03-14. \
                    The finance team approved $48,500.00 for server upgrades and storage backups on 2025-03-14. \
                    All regional offices completed mandatory compliance audits ahead of the April deadline. \
                    Dr. Elena Cruz confirmed that equipment calibration reduced power overhead by 18.5% across three facilities. \
                    Additional warehouse shelving requests were deferred until Q3 procurement opens.";
        let t0 = std::time::Instant::now();
        let sents = summarize_text("Quarterly Budget Review", text, 3);
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sents.len(), 3);
        assert!(elapsed_ms < 100.0);
        for s in &sents {
            assert!(text.contains(s.as_str()), "non-verbatim sentence: {s}");
        }
    }

    #[cfg(windows)]
    fn glyph_5x7(ch: char) -> [u8; 7] {
        match ch {
            'I' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x1F],
            'N' => [0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11],
            'V' => [0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04],
            'O' => [0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E],
            'C' => [0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E],
            'E' => [0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F],
            'T' => [0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04],
            'A' => [0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11],
            'L' => [0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F],
            '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
            '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
            '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
            '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
            _ => [0; 7],
        }
    }

    #[cfg(windows)]
    fn render_test_banner_rgba8(text: &str) -> (Vec<u8>, u32, u32) {
        let scale = 6u32;
        let pad = 40u32;
        let char_w = 7 * scale;
        let width = pad * 2 + (text.len() as u32) * char_w;
        let height = pad * 2 + 7 * scale;
        let mut rgba = vec![255u8; (width * height * 4) as usize];
        for (ci, ch) in text.chars().enumerate() {
            let rows = glyph_5x7(ch);
            let x0 = pad + (ci as u32) * char_w;
            for (ry, bits) in rows.iter().enumerate() {
                for cx in 0..5u32 {
                    if (bits >> (4 - cx)) & 1 == 1 {
                        for dy in 0..scale {
                            for dx in 0..scale {
                                let px = x0 + cx * scale + dx;
                                let py = pad + (ry as u32) * scale + dy;
                                let idx = ((py * width + px) * 4) as usize;
                                rgba[idx] = 0;
                                rgba[idx + 1] = 0;
                                rgba[idx + 2] = 0;
                                rgba[idx + 3] = 255;
                            }
                        }
                    }
                }
            }
        }
        (rgba, width, height)
    }

    #[cfg(windows)]
    #[test]
    fn windows_media_ocr_reads_synthesized_rgba8_and_returns_boxes() {
        let ocr = WinRtOcrProvider::new().expect("WinRT OCR available on Windows 11");
        let (rgba, w, h) = render_test_banner_rgba8("INVOICE TOTAL 1250");
        let res = ocr.recognize_rgba8(&rgba, w, h).expect("recognize_rgba8");
        let upper = res.text.to_uppercase();
        assert!(
            upper.contains("INVOICE") || upper.contains("TOTAL") || upper.contains("1250"),
            "unexpected OCR output: {:?}",
            res.text
        );
        assert!(!res.boxes.is_empty());
        for b in &res.boxes {
            assert!((0.0..=1.0).contains(&b.x));
            assert!((0.0..=1.0).contains(&b.y));
            assert!(b.w > 0.0 && b.h > 0.0);
        }
    }
}
