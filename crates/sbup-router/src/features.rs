use std::sync::OnceLock;

use regex::Regex;
use sbup_api::OcrWordBox;

pub const STRUCT_DIM: usize = 88;

fn struct_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]+").unwrap())
}

fn currency_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\$|€|£|¥|\b(?:usd|eur|gbp|php|total|subtotal|amount|balance)\b)")
            .unwrap()
    })
}

fn date_like_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:\d{1,2}[/\-.]\d{1,2}[/\-.]\d{2,4}|(?:19|20)\d{2}[-/]\d{1,2}[-/]\d{1,2}|(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+\d{1,2})\b",
        )
        .unwrap()
    })
}

fn email_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}").unwrap())
}

fn phone_zip_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b(?:\d{3}[-.\s]\d{3}[-.\s]\d{4}|\d{5}(?:-\d{4})?)\b").unwrap()
    })
}

fn underscore_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"_{3,}").unwrap())
}

fn checkbox_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?:\[\s*[xX0-9 ]?\s*\]|\(\s*[xX0-9 ]?\s*\))").unwrap())
}

fn header_key_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[ \t]*[A-Za-z][A-Za-z0-9 /#.\-]{1,24}:").unwrap())
}

fn bullet_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[ \t]*(?:[-*•·]|\d+[.)])[ \t]+").unwrap())
}

pub fn ocr_boxes_to_paragraphs(boxes: &[OcrWordBox]) -> (Vec<String>, Vec<[f32; 4]>) {
    let mut paras = Vec::with_capacity(boxes.len());
    let mut out_boxes = Vec::with_capacity(boxes.len());
    for wb in boxes {
        let t = wb.text.trim();
        if t.is_empty() {
            continue;
        }
        let x0 = wb.x.clamp(0.0, 1.0);
        let y0 = wb.y.clamp(0.0, 1.0);
        let x1 = (wb.x + wb.w).clamp(x0, 1.0);
        let y1 = (wb.y + wb.h).clamp(y0, 1.0);
        paras.push(t.to_string());
        out_boxes.push([x0, y0, x1, y1]);
    }
    (paras, out_boxes)
}

pub fn extract_head_zone_text(
    text: &str,
    paragraphs: Option<&[String]>,
    boxes: Option<&[[f32; 4]]>,
) -> String {
    let mut head_part = String::new();
    let mut tail_part = String::new();
    if let (Some(ps), Some(bs)) = (paragraphs, boxes) {
        if !ps.is_empty() && ps.len() == bs.len() {
            let mut top: Vec<(f32, &str)> = ps
                .iter()
                .zip(bs.iter())
                .filter_map(|(p, b)| {
                    let pt = p.trim();
                    if b[1] <= 0.28 && !pt.is_empty() {
                        Some((b[1], pt))
                    } else {
                        None
                    }
                })
                .collect();
            let mut bot: Vec<(f32, &str)> = ps
                .iter()
                .zip(bs.iter())
                .filter_map(|(p, b)| {
                    let pt = p.trim();
                    if b[1] >= 0.72 && !pt.is_empty() {
                        Some((b[1], pt))
                    } else {
                        None
                    }
                })
                .collect();
            if !top.is_empty() {
                top.sort_by(|a, b| a.0.total_cmp(&b.0));
                head_part = top
                    .into_iter()
                    .map(|(_, s)| s)
                    .collect::<Vec<_>>()
                    .join("\n")
                    .chars()
                    .take(420)
                    .collect();
            }
            if !bot.is_empty() {
                bot.sort_by(|a, b| a.0.total_cmp(&b.0));
                tail_part = bot
                    .into_iter()
                    .map(|(_, s)| s)
                    .collect::<Vec<_>>()
                    .join("\n")
                    .chars()
                    .take(280)
                    .collect();
            }
        }
    }
    if head_part.is_empty() {
        let chars: Vec<char> = text.chars().collect();
        let n = chars.len();
        if n > 0 {
            let cutoff = (n / 4).clamp(240, 420).min(n);
            head_part = chars[..cutoff].iter().collect();
            if n > cutoff + 120 {
                let tail_n = (n / 5).min(280);
                tail_part = chars[n - tail_n..].iter().collect();
            }
        }
    }
    if !tail_part.is_empty() {
        format!("{head_part}\n{tail_part}")
    } else {
        head_part
    }
}

pub fn extract_structural_features(
    text: &str,
    paragraphs: Option<&[String]>,
    boxes: Option<&[[f32; 4]]>,
) -> [f32; STRUCT_DIM] {
    let mut feats = [0.0f32; STRUCT_DIM];
    let n_chars = text.chars().count();
    let denom_chars = (n_chars.max(1)) as f64;

    let mut n_words = 0usize;
    let mut sum_word_chars = 0usize;
    for m in struct_word_re().find_iter(text) {
        n_words += 1;
        sum_word_chars += m.as_str().chars().count();
    }

    let lines: Vec<&str> = text.lines().filter(|ln| !ln.trim().is_empty()).collect();
    let n_lines = lines.len();
    let n_paras = match paragraphs {
        Some(ps) if !ps.is_empty() => ps.len(),
        _ => n_lines,
    };

    let mut alpha_cnt = 0usize;
    let mut digit_cnt = 0usize;
    let mut upper_cnt = 0usize;
    let mut punct_cnt = 0usize;
    let mut space_cnt = 0usize;
    let mut pct_cnt = 0usize;

    for ch in text.chars() {
        if ch.is_alphabetic() {
            alpha_cnt += 1;
            if ch.is_uppercase() {
                upper_cnt += 1;
            }
        }
        if ch.is_numeric() {
            digit_cnt += 1;
        }
        if ch.is_whitespace() {
            space_cnt += 1;
        } else if !ch.is_alphanumeric() {
            punct_cnt += 1;
        }
        if ch == '%' {
            pct_cnt += 1;
        }
    }

    feats[0] = (n_chars as f64).ln_1p() as f32;
    feats[1] = (n_words as f64).ln_1p() as f32;
    feats[2] = (n_lines as f64).ln_1p() as f32;
    feats[3] = (n_paras as f64).ln_1p() as f32;
    feats[4] = if n_words > 0 {
        (sum_word_chars as f64 / n_words as f64) as f32
    } else {
        0.0
    };
    feats[5] = if n_lines > 0 {
        (n_chars as f64 / n_lines as f64).ln_1p() as f32
    } else {
        0.0
    };
    feats[6] = (alpha_cnt as f64 / denom_chars) as f32;
    feats[7] = (digit_cnt as f64 / denom_chars) as f32;
    feats[8] = (upper_cnt as f64 / (alpha_cnt.max(1) as f64)) as f32;
    feats[9] = (punct_cnt as f64 / denom_chars) as f32;
    feats[10] = (space_cnt as f64 / denom_chars) as f32;
    feats[11] = (currency_re().find_iter(text).count() as f64).ln_1p() as f32;
    feats[12] = (pct_cnt as f64).ln_1p() as f32;
    feats[13] = (date_like_re().find_iter(text).count() as f64).ln_1p() as f32;
    feats[14] = (email_re().find_iter(text).count() as f64).ln_1p() as f32;
    feats[15] = (phone_zip_re().find_iter(text).count() as f64).ln_1p() as f32;
    feats[16] = (underscore_re().find_iter(text).count() as f64).ln_1p() as f32;
    feats[17] = (checkbox_re().find_iter(text).count() as f64).ln_1p() as f32;

    if n_lines > 0 {
        let mut header_lines = 0usize;
        let mut bullet_lines = 0usize;
        let mut numeric_lines = 0usize;
        for ln in &lines {
            if header_key_re().is_match(ln) {
                header_lines += 1;
            }
            if bullet_re().is_match(ln) {
                bullet_lines += 1;
            }
            let ln_digits = ln.chars().filter(|c| c.is_numeric()).count();
            let ln_len = ln.chars().count();
            let thresh = ((ln_len as f64 * 0.25) as usize).max(3);
            if ln_digits >= thresh {
                numeric_lines += 1;
            }
        }
        let nl = n_lines as f32;
        feats[18] = header_lines as f32 / nl;
        feats[19] = bullet_lines as f32 / nl;
        feats[20] = numeric_lines as f32 / nl;
    }

    if let (Some(ps), Some(bs)) = (paragraphs, boxes) {
        if !ps.is_empty() && ps.len() == bs.len() {
            let mut total_box_chars = 0.0f64;
            let mut top_chars = 0.0f64;
            let mut bot_chars = 0.0f64;
            let mut grid = [0.0f64; 64];
            for (para, b) in ps.iter().zip(bs.iter()) {
                let plen = para.trim().chars().count() as f64;
                if plen <= 0.0 {
                    continue;
                }
                let cx = (0.5 * (b[0] as f64 + b[2] as f64)).clamp(0.0, 0.9999);
                let cy = (0.5 * (b[1] as f64 + b[3] as f64)).clamp(0.0, 0.9999);
                let bx = ((cx * 8.0) as usize).min(7);
                let by = ((cy * 8.0) as usize).min(7);
                grid[by * 8 + bx] += plen;
                total_box_chars += plen;
                if cy < 0.25 {
                    top_chars += plen;
                }
                if cy > 0.75 {
                    bot_chars += plen;
                }
            }
            if total_box_chars > 0.0 {
                feats[21] = 0.0;
                feats[22] = (top_chars / total_box_chars) as f32;
                feats[23] = (bot_chars / total_box_chars) as f32;
                for i in 0..64 {
                    feats[24 + i] = (grid[i] / total_box_chars) as f32;
                }
            }
        }
    }

    feats
}
