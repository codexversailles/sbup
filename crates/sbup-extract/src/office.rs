use std::io::{Cursor, Read};

use zip::ZipArchive;

use crate::ExtractError;

const MAX_EMBEDDED_IMAGE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_XML_ENTRY_BYTES: usize = 8 * 1024 * 1024;
const MAX_ARCHIVE_XML_BUDGET_BYTES: usize = 16 * 1024 * 1024;
const MAX_EXTRACTED_OFFICE_CHARS: usize = 200_000;
const MAX_XLSX_SHEETS: usize = 20;
const MAX_XLSX_ROWS_PER_SHEET: usize = 1500;
const MAX_PPTX_SLIDES: usize = 60;

const EMBEDDED_IMAGE_EXTS: &[&str] = &["png", "jpg", "jpeg", "bmp", "tif", "tiff", "webp"];

pub(crate) fn unescape_xml(raw: &str) -> String {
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

pub(crate) fn extract_xml_paragraphs(
    xml: &str,
    paragraph_local: &str,
    text_local: &str,
) -> Vec<String> {
    let mut paragraphs = Vec::new();
    let mut cur_para = String::new();
    let mut total_chars = 0usize;
    let mut in_para = false;
    let mut in_text = false;

    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() && total_chars < MAX_EXTRACTED_OFFICE_CHARS {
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
                        total_chars += trimmed.len();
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
            } else if local == "tc" && is_closing {
                let trimmed = cur_para.trim().to_string();
                if !trimmed.is_empty() {
                    total_chars += trimmed.len();
                    paragraphs.push(trimmed);
                    cur_para.clear();
                }
            }
        } else {
            let next_tag = xml[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
            if in_para && in_text && cur_para.len() < 32_768 {
                cur_para.push_str(&unescape_xml(&xml[i..next_tag]));
            }
            i = next_tag;
        }
    }
    let tail = cur_para.trim().to_string();
    if !tail.is_empty() && total_chars < MAX_EXTRACTED_OFFICE_CHARS {
        paragraphs.push(tail);
    }
    paragraphs
}

fn numeric_xml_suffix(name: &str) -> u32 {
    let stem = name.rsplit('/').next().unwrap_or(name);
    let digits: String = stem.chars().filter(|c| c.is_ascii_digit()).collect();
    digits.parse::<u32>().unwrap_or(u32::MAX)
}

fn read_zip_text(
    archive: &mut ZipArchive<Cursor<&[u8]>>,
    name: &str,
    remaining_budget: &mut usize,
) -> Option<String> {
    if *remaining_budget == 0 {
        return None;
    }
    let entry = archive.by_name(name).ok()?;
    let cap = (*remaining_budget).min(MAX_XML_ENTRY_BYTES);
    let mut buf = Vec::with_capacity(cap.min(65_536));
    entry.take(cap as u64).read_to_end(&mut buf).ok()?;
    let was_capped = buf.len() >= cap;
    *remaining_budget = remaining_budget.saturating_sub(buf.len());
    let mut xml = String::from_utf8_lossy(&buf).into_owned();
    if was_capped {
        if let Some(last_gt) = xml.rfind('>') {
            xml.truncate(last_gt + 1);
        }
    }
    Some(xml)
}

pub fn extract_docx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut xml_budget = MAX_ARCHIVE_XML_BUDGET_BYTES;
    let mut headers: Vec<String> = Vec::new();
    let mut footers: Vec<String> = Vec::new();
    let mut has_footnotes = false;

    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index(i) {
            let name = entry.name().to_string();
            if name.starts_with("word/header") && name.ends_with(".xml") {
                headers.push(name);
            } else if name.starts_with("word/footer") && name.ends_with(".xml") {
                footers.push(name);
            } else if name == "word/footnotes.xml" {
                has_footnotes = true;
            }
        }
    }
    headers.sort_by_key(|n| numeric_xml_suffix(n));
    footers.sort_by_key(|n| numeric_xml_suffix(n));

    let body_text = read_zip_text(&mut archive, "word/document.xml", &mut xml_budget)
        .map(|xml| extract_xml_paragraphs(&xml, "p", "t").join("\n"))
        .unwrap_or_default();
    let body_alpha = body_text.chars().filter(|c| c.is_alphabetic()).count();
    if body_alpha < 10 {
        return Ok(String::new());
    }

    let mut sections: Vec<String> = Vec::new();
    for h in headers {
        if let Some(xml) = read_zip_text(&mut archive, &h, &mut xml_budget) {
            let paras = extract_xml_paragraphs(&xml, "p", "t");
            if !paras.is_empty() {
                sections.push(paras.join("\n"));
            }
        }
    }
    if !body_text.trim().is_empty() {
        sections.push(body_text);
    }
    if has_footnotes {
        if let Some(xml) = read_zip_text(&mut archive, "word/footnotes.xml", &mut xml_budget) {
            let paras = extract_xml_paragraphs(&xml, "p", "t");
            if !paras.is_empty() {
                sections.push(paras.join("\n"));
            }
        }
    }
    for f in footers {
        if let Some(xml) = read_zip_text(&mut archive, &f, &mut xml_budget) {
            let paras = extract_xml_paragraphs(&xml, "p", "t");
            if !paras.is_empty() {
                sections.push(paras.join("\n"));
            }
        }
    }
    Ok(sections.join("\n"))
}

fn extract_attr<'a>(tag: &'a str, attr: &str) -> Option<&'a str> {
    let pat_dq = format!("{attr}=\"");
    if let Some(pos) = tag.find(&pat_dq) {
        let rest = &tag[pos + pat_dq.len()..];
        if let Some(end) = rest.find('"') {
            return Some(&rest[..end]);
        }
    }
    let pat_sq = format!("{attr}='");
    if let Some(pos) = tag.find(&pat_sq) {
        let rest = &tag[pos + pat_sq.len()..];
        if let Some(end) = rest.find('\'') {
            return Some(&rest[..end]);
        }
    }
    None
}

fn extract_workbook_sheet_names(xml: &str) -> Vec<String> {
    let mut names = Vec::new();
    let mut i = 0usize;
    let bytes = xml.as_bytes();
    while i < bytes.len() {
        if bytes[i] == b'<' {
            let Some(end_rel) = xml[i..].find('>') else {
                break;
            };
            let tag = xml[i + 1..i + end_rel].trim();
            i += end_rel + 1;
            let first = tag.split_whitespace().next().unwrap_or("");
            let local = first.rsplit(':').next().unwrap_or(first);
            if local == "sheet" {
                if let Some(name) = extract_attr(tag, "name") {
                    let clean = unescape_xml(name).trim().to_string();
                    if !clean.is_empty() {
                        names.push(clean);
                    }
                }
            }
        } else {
            i = xml[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
        }
    }
    names
}

fn extract_xlsx_sheet_rows(xml: &str, shared_strings: &[String]) -> Vec<String> {
    let mut rows: Vec<String> = Vec::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut cell_type = String::new();
    let mut in_v = false;
    let mut in_inline_t = false;
    let mut cur_val = String::new();

    let mut total_chars = 0usize;
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len()
        && rows.len() < MAX_XLSX_ROWS_PER_SHEET
        && total_chars < MAX_EXTRACTED_OFFICE_CHARS
    {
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

            match local {
                "row" => {
                    if is_closing {
                        if !cur_row.is_empty() {
                            let joined = cur_row.join(" | ");
                            total_chars += joined.len();
                            rows.push(joined);
                            cur_row.clear();
                        }
                    } else if !is_self_closing {
                        cur_row.clear();
                    }
                }
                "c" => {
                    if is_closing {
                        cell_type.clear();
                        in_v = false;
                        in_inline_t = false;
                    } else if !is_self_closing {
                        cell_type = extract_attr(tag_inner, "t")
                            .unwrap_or("")
                            .to_string();
                        cur_val.clear();
                    }
                }
                "v" => {
                    if is_closing {
                        in_v = false;
                        let raw = cur_val.trim();
                        if !raw.is_empty() {
                            if cell_type == "s" {
                                if let Ok(idx) = raw.parse::<usize>() {
                                    if let Some(s) = shared_strings.get(idx) {
                                        if !s.trim().is_empty() {
                                            cur_row.push(s.trim().to_string());
                                        }
                                    }
                                }
                            } else {
                                cur_row.push(raw.to_string());
                            }
                        }
                        cur_val.clear();
                    } else if !is_self_closing {
                        in_v = true;
                        cur_val.clear();
                    }
                }
                "t" if cell_type == "inlineStr" => {
                    if is_closing {
                        in_inline_t = false;
                        let raw = cur_val.trim();
                        if !raw.is_empty() {
                            cur_row.push(raw.to_string());
                        }
                        cur_val.clear();
                    } else if !is_self_closing {
                        in_inline_t = true;
                        cur_val.clear();
                    }
                }
                _ => {}
            }
        } else {
            let next_tag = xml[i..].find('<').map(|p| i + p).unwrap_or(bytes.len());
            if in_v || in_inline_t {
                cur_val.push_str(&unescape_xml(&xml[i..next_tag]));
            }
            i = next_tag;
        }
    }
    rows
}

pub fn extract_xlsx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut xml_budget = MAX_ARCHIVE_XML_BUDGET_BYTES;
    let shared_strings = read_zip_text(&mut archive, "xl/sharedStrings.xml", &mut xml_budget)
        .map(|xml| extract_xml_paragraphs(&xml, "si", "t"))
        .unwrap_or_default();
    let sheet_names = read_zip_text(&mut archive, "xl/workbook.xml", &mut xml_budget)
        .map(|xml| extract_workbook_sheet_names(&xml))
        .unwrap_or_default();

    let mut sheet_paths: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            (name.starts_with("xl/worksheets/sheet") && name.ends_with(".xml")).then_some(name)
        })
        .collect();
    sheet_paths.sort_by_key(|n| numeric_xml_suffix(n));

    let mut out_sections: Vec<String> = Vec::new();
    for (idx, path) in sheet_paths.into_iter().take(MAX_XLSX_SHEETS).enumerate() {
        if let Some(xml) = read_zip_text(&mut archive, &path, &mut xml_budget) {
            let rows = extract_xlsx_sheet_rows(&xml, &shared_strings);
            if !rows.is_empty() {
                let heading = sheet_names
                    .get(idx)
                    .cloned()
                    .unwrap_or_else(|| format!("Sheet {}", idx + 1));
                out_sections.push(format!("## {heading}\n{}", rows.join("\n")));
            }
        }
    }
    if out_sections.is_empty() && !shared_strings.is_empty() {
        return Ok(shared_strings.join("\n"));
    }
    Ok(out_sections.join("\n\n"))
}

pub fn extract_pptx_bytes(bytes: &[u8]) -> Result<String, ExtractError> {
    let mut archive = ZipArchive::new(Cursor::new(bytes))?;
    let mut xml_budget = MAX_ARCHIVE_XML_BUDGET_BYTES;
    let mut slide_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            (name.starts_with("ppt/slides/slide") && name.ends_with(".xml")).then_some(name)
        })
        .collect();
    slide_names.sort_by_key(|n| numeric_xml_suffix(n));

    let mut notes_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let name = archive.by_index(i).ok()?.name().to_string();
            (name.starts_with("ppt/notesSlides/notesSlide") && name.ends_with(".xml"))
                .then_some(name)
        })
        .collect();
    notes_names.sort_by_key(|n| numeric_xml_suffix(n));

    let mut slides = Vec::new();
    for name in slide_names.into_iter().take(MAX_PPTX_SLIDES) {
        if let Some(xml) = read_zip_text(&mut archive, &name, &mut xml_budget) {
            let paras = extract_xml_paragraphs(&xml, "p", "t");
            if !paras.is_empty() {
                slides.push(paras.join("\n"));
            }
        }
    }
    for name in notes_names.into_iter().take(MAX_PPTX_SLIDES) {
        if let Some(xml) = read_zip_text(&mut archive, &name, &mut xml_budget) {
            let paras = extract_xml_paragraphs(&xml, "p", "t");
            if !paras.is_empty() {
                slides.push(paras.join("\n"));
            }
        }
    }
    Ok(slides.join("\n\n"))
}

fn extract_zip_embedded_images(
    bytes: &[u8],
    media_prefix: &str,
    max_images: usize,
) -> Vec<Vec<u8>> {
    let Ok(mut archive) = ZipArchive::new(Cursor::new(bytes)) else {
        return Vec::new();
    };
    let mut media_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let entry = archive.by_index(i).ok()?;
            let name = entry.name().to_string();
            if !name.starts_with(media_prefix) || entry.size() == 0 || entry.size() > MAX_EMBEDDED_IMAGE_BYTES {
                return None;
            }
            let ext = name
                .rsplit('.')
                .next()
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            EMBEDDED_IMAGE_EXTS.contains(&ext.as_str()).then_some(name)
        })
        .collect();
    media_names.sort_by_key(|n| numeric_xml_suffix(n));

    let mut out = Vec::new();
    for name in media_names.into_iter().take(max_images) {
        if let Ok(entry) = archive.by_name(&name) {
            let mut buf = Vec::new();
            if entry
                .take(MAX_EMBEDDED_IMAGE_BYTES + 1)
                .read_to_end(&mut buf)
                .is_ok()
                && !buf.is_empty()
                && (buf.len() as u64) <= MAX_EMBEDDED_IMAGE_BYTES
            {
                out.push(buf);
            }
        }
    }
    out
}

fn extract_rels_media_targets(xml: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(pos) = rest.find("Target=") {
        let after = &rest[pos + 7..];
        let Some(quote) = after.chars().next() else {
            break;
        };
        if quote != '"' && quote != '\'' {
            rest = after;
            continue;
        }
        let inner = &after[1..];
        let Some(end) = inner.find(quote) else {
            break;
        };
        let target = &inner[..end];
        if let Some(idx) = target.find("media/") {
            out.push(format!("word/{}", &target[idx..]));
        }
        rest = &inner[end + 1..];
    }
    out
}

pub fn extract_docx_embedded_images(bytes: &[u8], max_images: usize) -> Vec<Vec<u8>> {
    let Ok(mut archive) = ZipArchive::new(Cursor::new(bytes)) else {
        return Vec::new();
    };
    let mut header_footer_media: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut doc_media: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut rel_names: Vec<String> = Vec::new();
    for i in 0..archive.len() {
        if let Ok(entry) = archive.by_index(i) {
            let name = entry.name().to_string();
            if name.starts_with("word/_rels/") && name.ends_with(".rels") {
                rel_names.push(name);
            }
        }
    }
    let mut rel_budget = MAX_ARCHIVE_XML_BUDGET_BYTES;
    for name in rel_names {
        if let Some(xml) = read_zip_text(&mut archive, &name, &mut rel_budget) {
            let targets = extract_rels_media_targets(&xml);
            if name == "word/_rels/document.xml.rels" {
                doc_media.extend(targets);
            } else if name.contains("header") || name.contains("footer") {
                header_footer_media.extend(targets);
            }
        }
    }

    let mut media_names: Vec<String> = (0..archive.len())
        .filter_map(|i| {
            let entry = archive.by_index(i).ok()?;
            let name = entry.name().to_string();
            if !name.starts_with("word/media/")
                || entry.size() == 0
                || entry.size() > MAX_EMBEDDED_IMAGE_BYTES
            {
                return None;
            }
            if header_footer_media.contains(&name) && !doc_media.contains(&name) {
                return None;
            }
            let ext = name
                .rsplit('.')
                .next()
                .map(str::to_ascii_lowercase)
                .unwrap_or_default();
            EMBEDDED_IMAGE_EXTS.contains(&ext.as_str()).then_some(name)
        })
        .collect();
    media_names.sort_by_key(|n| numeric_xml_suffix(n));

    let mut out = Vec::new();
    for name in media_names.into_iter().take(max_images) {
        if let Ok(entry) = archive.by_name(&name) {
            let mut buf = Vec::new();
            if entry
                .take(MAX_EMBEDDED_IMAGE_BYTES + 1)
                .read_to_end(&mut buf)
                .is_ok()
                && !buf.is_empty()
                && (buf.len() as u64) <= MAX_EMBEDDED_IMAGE_BYTES
            {
                out.push(buf);
            }
        }
    }
    out
}

pub fn extract_pptx_embedded_images(bytes: &[u8], max_images: usize) -> Vec<Vec<u8>> {
    extract_zip_embedded_images(bytes, "ppt/media/", max_images)
}
