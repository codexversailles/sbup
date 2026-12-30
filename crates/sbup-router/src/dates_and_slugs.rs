use std::collections::HashSet;
use std::path::Path;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use regex::Regex;
use sbup_contracts::{
    ALLOWED_DOCUMENT_EXTENSIONS, BaseCategory, RoutePlanV2, RouteSource, is_valid_iso_date,
};
use sbup_ntfs::{ResolveOptions, sanitize_filename_slug, validate_relative_path};

use crate::RouterError;

pub const MIN_VALID_YEAR: i32 = 1940;
pub const REVIEW_FOLDER: &str = "review_queue";

pub fn current_utc_year() -> i32 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_767_225_600);
    let days = secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }) as i32
}

fn version_with_prefix_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:v|ver|version|sdk|rel|release|build|rev|patch|api|pkg|lib|node|python|rust|cargo|dotnet|java|go|sec|section|chap|chapter|fig|table)\.?\s*\d{1,3}\.\d{1,3}\.\d{1,4}(?:\.\d{1,4})?(?:-[A-Za-z0-9._-]+)?\b",
        )
        .unwrap()
    })
}

fn bare_v_semver_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\bv\d{1,3}\.\d{1,3}\.\d{1,4}(?:\.\d{1,4})?(?:-[A-Za-z0-9._-]+)?\b")
            .unwrap()
    })
}

fn ipv4_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b").unwrap())
}

fn ocr_num_span_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(^|[^A-Za-z])([0-9OoIl]{1,4}[/\-.][0-9OoIl]{1,2}[/\-.][0-9OoIl]{2,4})($|[^A-Za-z])")
            .unwrap()
    })
}

fn ocr_year_token_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\b([12][0-9OoIl]{3})\b").unwrap())
}

fn iso_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b((?:19|20)[0-9]{2})[-/](0?[1-9]|1[0-2])[-/](0?[1-9]|[12][0-9]|3[01])\b")
            .unwrap()
    })
}

fn month_day_year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?\s+([0-3]?[0-9])(?:st|nd|rd|th)?,?\s+((?:19|20)[0-9]{2}|[0-9]{2})\b",
        )
        .unwrap()
    })
}

fn day_month_year_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b([0-3]?[0-9])(?:st|nd|rd|th)?[\s\-]+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?,?[\s\-]+((?:19|20)[0-9]{2}|[0-9]{2})\b",
        )
        .unwrap()
    })
}

fn dot_dmy_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b([0-3]?[0-9])\.(0?[1-9]|1[0-2])\.((?:19|20)[0-9]{2}|[0-9]{2})\b").unwrap()
    })
}

fn slash_or_dash_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b([0-3]?[0-9])[/\-]([0-3]?[0-9])[/\-]((?:19|20)[0-9]{2}|[0-9]{2})\b").unwrap()
    })
}

fn strong_date_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:invoice\s+date|inv\s+date|date\s+of\s+issue|effective\s+date|prepared|published|datum\s*/\s*date|datum|dated|date)\s*[:\-]?\s*$",
        )
        .unwrap()
    })
}

fn penalty_date_cue_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:form\s+[0-9a-z\-]+|rev(?:ision)?|wml|page\s+[0-9]|born|dob|effective\s+[a-z]+)\s*[:\-]?\s*$",
        )
        .unwrap()
    })
}

fn dot_version_context_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:version|ver|sdk|build|release|patch|driver|firmware|runtime|engine|package|pkg|library|lib|app|os|win|windows|ubuntu|linux|android|ios|chrome|firefox|edge|office|python|rust|cargo|node|npm|dotnet|java|kernel)\s*[:\-=#]?\s*$",
        )
        .unwrap()
    })
}

fn title_label_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:vendor|subject|title|bill\s+from|from|client|customer)\s*:\s*(.+)$")
            .unwrap()
    })
}

fn boilerplate_line_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:\d{4,}\s*[-–—]|[-–—*\s]*scan\s+header|page\s+\d+|interoffice\s+memorandum|accounts\s+payable\s+voucher|curriculum\s+vitae|file\s+folder\s+tab\s+label|to\s*:|cc\s*:|bcc\s*:|date\s*:|invoice\s*(?:no|number|#)\s*:|please\s+print|\[handwritten)",
        )
        .unwrap()
    })
}

fn slug_word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]{2,}").unwrap())
}

const STOP_SLUG_WORDS: &[&str] = &[
    "the", "and", "for", "from", "with", "inc", "llc", "ltd", "corp", "company", "co", "ag",
    "gmbh", "llp", "date", "invoice", "page", "of", "to", "in", "on", "at",
];

fn month_from_name(raw: &str) -> Option<u32> {
    let lower = raw.to_ascii_lowercase();
    let prefix: String = lower.chars().take(3).collect();
    match prefix.as_str() {
        "jan" => Some(1),
        "feb" => Some(2),
        "mar" => Some(3),
        "apr" => Some(4),
        "may" => Some(5),
        "jun" => Some(6),
        "jul" => Some(7),
        "aug" => Some(8),
        "sep" => Some(9),
        "oct" => Some(10),
        "nov" => Some(11),
        "dec" => Some(12),
        _ => None,
    }
}

pub fn count_alpha_chars(text: &str) -> usize {
    text.chars().filter(|c| c.is_alphabetic()).count()
}

pub fn has_sufficient_text(text: &str, min_alpha_chars: usize) -> (bool, usize) {
    let cnt = count_alpha_chars(text);
    (cnt >= min_alpha_chars, cnt)
}

fn mask_matches_with_spaces(input: &str, re: &Regex) -> String {
    let mut bytes = input.as_bytes().to_vec();
    for m in re.find_iter(input) {
        for b in &mut bytes[m.start()..m.end()] {
            if *b != b'\n' && *b != b'\r' {
                *b = b' ';
            }
        }
    }
    String::from_utf8(bytes).unwrap_or_else(|_| input.to_string())
}

fn translate_ocr_digits(raw: &str) -> String {
    let digit_count = raw.chars().filter(|c| c.is_ascii_digit()).count();
    if digit_count < 3 {
        return raw.to_string();
    }
    raw.chars()
        .map(|c| match c {
            'O' | 'o' => '0',
            'I' | 'l' => '1',
            other => other,
        })
        .collect()
}

fn repair_ocr_digits_in_date_spans(text: &str) -> String {
    let pass1 = ocr_num_span_re().replace_all(text, |caps: &regex::Captures<'_>| {
        let p = caps.get(1).map(|m| m.as_str()).unwrap_or("");
        let mid = caps.get(2).map(|m| m.as_str()).unwrap_or("");
        let s = caps.get(3).map(|m| m.as_str()).unwrap_or("");
        format!("{p}{}{s}", translate_ocr_digits(mid))
    });
    ocr_year_token_re()
        .replace_all(&pass1, |caps: &regex::Captures<'_>| {
            let tok = caps.get(1).map(|m| m.as_str()).unwrap_or("");
            translate_ocr_digits(tok)
        })
        .into_owned()
}

fn expand_year(raw_year: &str, max_year: i32) -> Option<i32> {
    let val: i32 = raw_year.parse().ok()?;
    let year = if raw_year.len() == 2 {
        if val >= 50 { 1900 + val } else { 2000 + val }
    } else {
        val
    };
    if (MIN_VALID_YEAR..=max_year).contains(&year) {
        Some(year)
    } else {
        None
    }
}

fn try_valid_iso(year: Option<i32>, month: u32, day: u32, max_year: i32) -> Option<String> {
    let y = year?;
    let iso = format!("{y:04}-{month:02}-{day:02}");
    if is_valid_iso_date(&iso, max_year) && y >= MIN_VALID_YEAR {
        Some(iso)
    } else {
        None
    }
}

fn prefix_window(text: &str, byte_start: usize, max_back_bytes: usize) -> &str {
    let line_start = text[..byte_start].rfind('\n').map(|i| i + 1).unwrap_or(0);
    let mut from = byte_start.saturating_sub(max_back_bytes).max(line_start);
    while from < byte_start && !text.is_char_boundary(from) {
        from += 1;
    }
    &text[from..byte_start]
}

fn score_date_context(text: &str, start: usize, base_priority: f64) -> f64 {
    let prefix = prefix_window(text, start, 42);
    let mut score = base_priority;
    if strong_date_cue_re().is_match(prefix) {
        score += 4.0;
    }
    if penalty_date_cue_re().is_match(prefix) {
        score -= 3.5;
    }
    let rel_pos = start as f64 / (text.len().max(1) as f64);
    score += (1.0 - rel_pos).max(0.0) * 1.2;
    score
}

pub fn extract_iso_date(text: &str, max_year: i32) -> Option<String> {
    if text.trim().is_empty() {
        return None;
    }
    let shielded1 = mask_matches_with_spaces(text, version_with_prefix_re());
    let shielded2 = mask_matches_with_spaces(&shielded1, bare_v_semver_re());
    let shielded3 = mask_matches_with_spaces(&shielded2, ipv4_re());
    let repaired = repair_ocr_digits_in_date_spans(&shielded3);

    let mut candidates: Vec<(f64, usize, String)> = Vec::new();

    for caps in iso_re().captures_iter(&repaired) {
        let m0 = caps.get(0)?;
        let y: i32 = caps[1].parse().ok()?;
        let mo: u32 = caps[2].parse().ok()?;
        let dy: u32 = caps[3].parse().ok()?;
        if let Some(iso) = try_valid_iso(Some(y), mo, dy, max_year) {
            candidates.push((score_date_context(&repaired, m0.start(), 3.0), m0.start(), iso));
        }
    }

    for caps in month_day_year_re().captures_iter(&repaired) {
        let m0 = caps.get(0)?;
        let mo = month_from_name(&caps[1]);
        let dy: Option<u32> = caps[2].parse().ok();
        let yr = expand_year(&caps[3], max_year);
        if let (Some(m_val), Some(d_val)) = (mo, dy) {
            if let Some(iso) = try_valid_iso(yr, m_val, d_val, max_year) {
                candidates.push((score_date_context(&repaired, m0.start(), 2.8), m0.start(), iso));
            }
        }
    }

    for caps in day_month_year_re().captures_iter(&repaired) {
        let m0 = caps.get(0)?;
        let dy: Option<u32> = caps[1].parse().ok();
        let mo = month_from_name(&caps[2]);
        let yr = expand_year(&caps[3], max_year);
        if let (Some(m_val), Some(d_val)) = (mo, dy) {
            if let Some(iso) = try_valid_iso(yr, m_val, d_val, max_year) {
                candidates.push((score_date_context(&repaired, m0.start(), 2.8), m0.start(), iso));
            }
        }
    }

    for caps in dot_dmy_re().captures_iter(&repaired) {
        let m0 = caps.get(0)?;
        let prefix = prefix_window(&repaired, m0.start(), 48);
        if dot_version_context_re().is_match(prefix) {
            continue;
        }
        let dy: Option<u32> = caps[1].parse().ok();
        let mo: Option<u32> = caps[2].parse().ok();
        let yr = expand_year(&caps[3], max_year);
        if let (Some(d_val), Some(m_val)) = (dy, mo) {
            if let Some(iso) = try_valid_iso(yr, m_val, d_val, max_year) {
                candidates.push((score_date_context(&repaired, m0.start(), 2.5), m0.start(), iso));
            }
        }
    }

    for caps in slash_or_dash_re().captures_iter(&repaired) {
        let m0 = caps.get(0)?;
        let a: Option<u32> = caps[1].parse().ok();
        let b: Option<u32> = caps[2].parse().ok();
        let yr = expand_year(&caps[3], max_year);
        if let (Some(av), Some(bv)) = (a, b) {
            let iso = if (1..=12).contains(&av) && (1..=31).contains(&bv) {
                try_valid_iso(yr, av, bv, max_year)
            } else if (1..=12).contains(&bv) && (1..=31).contains(&av) {
                try_valid_iso(yr, bv, av, max_year)
            } else {
                None
            };
            if let Some(val) = iso {
                candidates.push((score_date_context(&repaired, m0.start(), 2.0), m0.start(), val));
            }
        }
    }

    if candidates.is_empty() {
        return None;
    }
    candidates.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    Some(candidates.remove(0).2)
}

pub fn infer_safe_extension(old_path: &str) -> String {
    let ext = Path::new(old_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if ALLOWED_DOCUMENT_EXTENSIONS.contains(&ext.as_str()) {
        ext
    } else {
        "txt".to_string()
    }
}

pub fn extract_title_slug(
    text: &str,
    fallback_category: &str,
    paragraphs: Option<&[String]>,
    boxes: Option<&[[f32; 4]]>,
    max_len: usize,
) -> String {
    let mut candidate_lines: Vec<String> = Vec::new();
    if let (Some(ps), Some(bs)) = (paragraphs, boxes) {
        if !ps.is_empty() && ps.len() == bs.len() {
            let mut top: Vec<(f32, String)> = ps
                .iter()
                .zip(bs.iter())
                .filter_map(|(p, b)| {
                    let s = p.trim();
                    if b[1] <= 0.30 && !s.is_empty() {
                        Some((b[1], s.to_string()))
                    } else {
                        None
                    }
                })
                .collect();
            top.sort_by(|a, b| a.0.total_cmp(&b.0));
            for (_, s) in top.into_iter().take(8) {
                candidate_lines.push(s);
            }
        }
    }
    if candidate_lines.is_empty() {
        for ln in text.lines().map(str::trim).filter(|s| !s.is_empty()).take(10) {
            candidate_lines.push(ln.to_string());
        }
    }

    let mut preferred = String::new();
    for line in &candidate_lines {
        if let Some(caps) = title_label_re().captures(line) {
            let val = caps[1].trim();
            if count_alpha_chars(val) >= 3 {
                preferred = val.to_string();
                break;
            }
        }
    }
    if preferred.is_empty() {
        for line in &candidate_lines {
            if boilerplate_line_re().is_match(line) {
                continue;
            }
            if count_alpha_chars(line) >= 4 {
                preferred = line.clone();
                break;
            }
        }
    }

    let raw_slug = if preferred.is_empty() {
        fallback_category.to_string()
    } else {
        let words: Vec<String> = slug_word_re()
            .find_iter(&preferred)
            .map(|m| m.as_str().to_ascii_lowercase())
            .filter(|w| !STOP_SLUG_WORDS.contains(&w.as_str()) && !w.chars().all(|c| c.is_ascii_digit()))
            .take(4)
            .collect();
        if words.is_empty() {
            preferred
        } else {
            words.join("-")
        }
    };

    let clean_with_ext = sanitize_filename_slug(&raw_slug, "txt", max_len.max(8))
        .unwrap_or_else(|_| "document.txt".to_string());
    clean_with_ext
        .strip_suffix(".txt")
        .unwrap_or("document")
        .to_string()
}

pub struct RoutePlanInput<'a> {
    pub old_path: &'a str,
    pub text: &'a str,
    pub paragraphs: Option<&'a [String]>,
    pub boxes: Option<&'a [[f32; 4]]>,
    pub base_category: BaseCategory,
    pub fine_category: Option<String>,
    pub personal_folder: Option<String>,
    pub confidence: f32,
    pub route_source: RouteSource,
    pub confidence_threshold: f32,
    pub min_alpha_chars: usize,
    pub max_year: i32,
    pub keep_original_names: bool,
    pub allow_empty_text: bool,
}

fn base_category_slug(cat: BaseCategory) -> &'static str {
    match cat {
        BaseCategory::FinanceReceipts => "finance_receipts",
        BaseCategory::FormsApplications => "forms_applications",
        BaseCategory::LettersMemos => "letters_memos",
        BaseCategory::EmailsMessages => "emails_messages",
        BaseCategory::ReportsAcademic => "reports_academic",
        BaseCategory::SpecsManuals => "specs_manuals",
        BaseCategory::SlidesMedia => "slides_media",
        BaseCategory::ResumesProfiles => "resumes_profiles",
        BaseCategory::PhotosEvents => "photos",
        BaseCategory::Screenshots => "screenshot",
        BaseCategory::SavedImages => "saved_image",
        BaseCategory::Videos => "video",
        BaseCategory::Audio => "audio",
        BaseCategory::Archives => "archive",
        BaseCategory::Installers => "installer",
        BaseCategory::DesignAnd3d => "design_3d",
        BaseCategory::Fonts => "font",
        BaseCategory::CodeAndData => "code_data",
        BaseCategory::PersonalFolder => "personal",
        BaseCategory::Other => "other",
    }
}

pub fn is_sortable_document_path(rel_path: &str) -> bool {
    let base = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    if base.is_empty() || base == "desktop.ini" || base == "thumbs.db" || base.starts_with("~$") {
        return false;
    }
    let ext = Path::new(rel_path)
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    ALLOWED_DOCUMENT_EXTENSIONS.contains(&ext.as_str())
}

fn preserve_safe_original_filename(old_path: &str, ext: &str) -> Result<String, RouterError> {
    let raw_name = Path::new(old_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("");
    let cleaned_stem = Path::new(raw_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document")
        .trim()
        .trim_end_matches(|c: char| c == '.' || c == ' ');
    let candidate = format!("{cleaned_stem}.{ext}");
    let fits_schema = candidate.chars().count() <= 125
        && candidate
            .chars()
            .next()
            .map(|c| c.is_alphanumeric())
            .unwrap_or(false)
        && candidate.chars().all(|c| {
            c.is_alphanumeric()
                || matches!(
                    c,
                    ' ' | '_'
                        | '.'
                        | '-'
                        | '\u{2013}'
                        | '\u{2014}'
                        | '('
                        | ')'
                        | ','
                        | '\''
                        | '&'
                        | '+'
                        | '['
                        | ']'
                        | '@'
                        | '#'
                )
        });
    if fits_schema && validate_relative_path(&candidate, ResolveOptions::default()).is_ok() {
        Ok(candidate)
    } else {
        Ok(sanitize_filename_slug(cleaned_stem, ext, 84)?)
    }
}

pub fn build_route_plan(input: RoutePlanInput<'_>) -> Result<RoutePlanV2, RouterError> {
    let ext = infer_safe_extension(input.old_path);
    let (ok_text, _) = has_sufficient_text(input.text, input.min_alpha_chars);
    let clamped_conf = (input.confidence.clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0;

    let original_stem = Path::new(input.old_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document");

    if !ok_text && !input.allow_empty_text {
        let safe_name = if input.keep_original_names {
            preserve_safe_original_filename(input.old_path, &ext)?
        } else {
            let safe_stem_full = sanitize_filename_slug(original_stem, &ext, 40)?;
            let stem_only = safe_stem_full
                .rsplit_once('.')
                .map(|(s, _)| s)
                .unwrap_or("unreadable");
            format!("review_other_{stem_only}.{ext}")
        };
        let plan = RoutePlanV2 {
            schema_version: "2.0.0".to_string(),
            base_category: BaseCategory::Other,
            fine_category: None,
            iso_date: None,
            target_folder: REVIEW_FOLDER.to_string(),
            suggested_filename: safe_name,
            confidence: 0.0,
            needs_review: true,
            route_source: RouteSource::ReviewFallback,
        };
        plan.validate(input.max_year)?;
        return Ok(plan);
    }

    let iso_date = extract_iso_date(input.text, input.max_year);
    let needs_review = input.base_category == BaseCategory::Other
        || clamped_conf < input.confidence_threshold
        || input.route_source == RouteSource::ReviewFallback;

    let raw_target_folder = if needs_review {
        REVIEW_FOLDER.to_string()
    } else if let Some(pf) = input.personal_folder {
        pf
    } else {
        let base_folder = input.base_category.default_folder();
        if let Some(ref dt) = iso_date {
            format!("{base_folder}/{}", &dt[0..4])
        } else {
            base_folder.to_string()
        }
    };

    let target_folder = validate_relative_path(&raw_target_folder, ResolveOptions::default())
        .unwrap_or_else(|_| REVIEW_FOLDER.to_string());

    let suggested_filename = if input.keep_original_names {
        preserve_safe_original_filename(input.old_path, &ext)?
    } else {
        let cat_slug = base_category_slug(input.base_category);
        let slug = extract_title_slug(
            input.text,
            cat_slug,
            input.paragraphs,
            input.boxes,
            28,
        );
        let date_prefix = iso_date.as_deref().unwrap_or("undated");
        let combined_stem = format!("{date_prefix}_{cat_slug}_{slug}");
        sanitize_filename_slug(&combined_stem, &ext, 74)?
    };

    let plan = RoutePlanV2 {
        schema_version: "2.0.0".to_string(),
        base_category: input.base_category,
        fine_category: input.fine_category,
        iso_date,
        target_folder,
        suggested_filename,
        confidence: clamped_conf,
        needs_review,
        route_source: if needs_review {
            RouteSource::ReviewFallback
        } else {
            input.route_source
        },
    };
    plan.validate(input.max_year)?;
    Ok(plan)
}

pub fn disambiguate_batch_destinations(
    plans: &mut [RoutePlanV2],
    occupied_rel_paths: &HashSet<String>,
) {
    let mut used: HashSet<String> = occupied_rel_paths
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    for plan in plans.iter_mut() {
        let mut candidate = format!("{}/{}", plan.target_folder, plan.suggested_filename);
        if !used.contains(&candidate.to_ascii_lowercase()) {
            used.insert(candidate.to_ascii_lowercase());
            continue;
        }
        let (stem, ext) = plan
            .suggested_filename
            .rsplit_once('.')
            .map(|(s, e)| (s.to_string(), e.to_string()))
            .unwrap_or_else(|| (plan.suggested_filename.clone(), "txt".to_string()));
        let mut n = 2usize;
        loop {
            let trimmed_stem: String = stem.chars().take(68).collect();
            let next_name = format!("{trimmed_stem}_{n}.{ext}");
            candidate = format!("{}/{}", plan.target_folder, next_name);
            if !used.contains(&candidate.to_ascii_lowercase()) {
                plan.suggested_filename = next_name;
                used.insert(candidate.to_ascii_lowercase());
                break;
            }
            n += 1;
        }
    }
}
