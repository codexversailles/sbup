use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use regex::{Captures, Regex};
use serde::Deserialize;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SanitizerError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("regex compile error: {0}")]
    Regex(#[from] regex::Error),
}

#[derive(Debug, Clone, Deserialize)]
struct DehyphenRulesJson {
    enabled: bool,
    pattern: String,
    preserve_prefixes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
struct EmailRulesJson {
    enabled: bool,
    drop_header_line_pattern: String,
    truncate_thread_marker_patterns: Vec<String>,
    drop_quote_line_pattern: String,
}

#[derive(Debug, Clone, Deserialize)]
struct HeaderFooterRulesJson {
    enabled: bool,
    top_lines_window: usize,
    bottom_lines_window: usize,
    min_page_occurrences: usize,
    min_page_ratio: f64,
    max_line_length: usize,
    digit_normalization_pattern: String,
    standalone_page_number_pattern: String,
}

#[derive(Debug, Clone, Deserialize)]
struct TableRulesJson {
    enabled: bool,
    drop_border_line_pattern: String,
    dot_leader_pattern: String,
    dot_leader_replacement: String,
    column_gap_pattern: String,
    column_gap_replacement: String,
    pipe_border_pattern: String,
    pipe_cell_separator_pattern: String,
}

#[derive(Debug, Clone, Deserialize)]
struct WhitespaceRulesJson {
    enabled: bool,
    trailing_spaces_pattern: String,
    excess_blank_lines_pattern: String,
    excess_blank_lines_replacement: String,
}

#[derive(Debug, Clone, Deserialize)]
struct SanitizerRulesFile {
    dehyphenate_line_wraps: DehyphenRulesJson,
    strip_email_noise: EmailRulesJson,
    strip_repeated_headers_footers: HeaderFooterRulesJson,
    normalize_tables: TableRulesJson,
    collapse_whitespace: WhitespaceRulesJson,
}

#[derive(Debug, Clone)]
pub struct SanitizerRules {
    dehyphenate_enabled: bool,
    dehyphenate_re: Regex,
    preserve_prefixes: HashSet<String>,
    email_enabled: bool,
    drop_header_re: Regex,
    truncate_thread_res: Vec<Regex>,
    drop_quote_re: Regex,
    headers_footers_enabled: bool,
    top_lines_window: usize,
    bottom_lines_window: usize,
    min_page_occurrences: usize,
    min_page_ratio: f64,
    max_line_length: usize,
    digit_norm_re: Regex,
    standalone_page_num_re: Regex,
    tables_enabled: bool,
    drop_border_re: Regex,
    dot_leader_re: Regex,
    dot_leader_replacement: String,
    column_gap_re: Regex,
    column_gap_replacement: String,
    pipe_border_re: Regex,
    pipe_sep_re: Regex,
    collapse_whitespace_enabled: bool,
    trailing_spaces_re: Regex,
    excess_blank_lines_re: Regex,
    excess_blank_lines_replacement: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageDelta {
    pub stage: &'static str,
    pub chars_before: usize,
    pub chars_after: usize,
    pub chars_removed: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SanitizeReport {
    pub raw_text: String,
    pub cleaned_text: String,
    pub stages: Vec<StageDelta>,
}

impl SanitizerRules {
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self, SanitizerError> {
        let raw = fs::read_to_string(path)?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, SanitizerError> {
        let f: SanitizerRulesFile = serde_json::from_str(raw.trim_start_matches('\u{feff}'))?;
        let truncate_thread_res = f
            .strip_email_noise
            .truncate_thread_marker_patterns
            .iter()
            .map(|p| Regex::new(p))
            .collect::<Result<Vec<_>, _>>()?;
        let trailing_pattern = format!("(?m){}", f.collapse_whitespace.trailing_spaces_pattern);
        Ok(Self {
            dehyphenate_enabled: f.dehyphenate_line_wraps.enabled,
            dehyphenate_re: Regex::new(&f.dehyphenate_line_wraps.pattern)?,
            preserve_prefixes: f
                .dehyphenate_line_wraps
                .preserve_prefixes
                .into_iter()
                .map(|s| s.to_ascii_lowercase())
                .collect(),
            email_enabled: f.strip_email_noise.enabled,
            drop_header_re: Regex::new(&f.strip_email_noise.drop_header_line_pattern)?,
            truncate_thread_res,
            drop_quote_re: Regex::new(&f.strip_email_noise.drop_quote_line_pattern)?,
            headers_footers_enabled: f.strip_repeated_headers_footers.enabled,
            top_lines_window: f.strip_repeated_headers_footers.top_lines_window,
            bottom_lines_window: f.strip_repeated_headers_footers.bottom_lines_window,
            min_page_occurrences: f.strip_repeated_headers_footers.min_page_occurrences,
            min_page_ratio: f.strip_repeated_headers_footers.min_page_ratio,
            max_line_length: f.strip_repeated_headers_footers.max_line_length,
            digit_norm_re: Regex::new(&f.strip_repeated_headers_footers.digit_normalization_pattern)?,
            standalone_page_num_re: Regex::new(
                &f.strip_repeated_headers_footers.standalone_page_number_pattern,
            )?,
            tables_enabled: f.normalize_tables.enabled,
            drop_border_re: Regex::new(&f.normalize_tables.drop_border_line_pattern)?,
            dot_leader_re: Regex::new(&f.normalize_tables.dot_leader_pattern)?,
            dot_leader_replacement: f.normalize_tables.dot_leader_replacement,
            column_gap_re: Regex::new(&f.normalize_tables.column_gap_pattern)?,
            column_gap_replacement: f.normalize_tables.column_gap_replacement,
            pipe_border_re: Regex::new(&f.normalize_tables.pipe_border_pattern)?,
            pipe_sep_re: Regex::new(&f.normalize_tables.pipe_cell_separator_pattern)?,
            collapse_whitespace_enabled: f.collapse_whitespace.enabled,
            trailing_spaces_re: Regex::new(&trailing_pattern)?,
            excess_blank_lines_re: Regex::new(&f.collapse_whitespace.excess_blank_lines_pattern)?,
            excess_blank_lines_replacement: f.collapse_whitespace.excess_blank_lines_replacement,
        })
    }
}

fn normalize_newlines(text: &str) -> String {
    text.replace("\r\n", "\n").replace('\r', "\n")
}

fn header_footer_key(line: &str, digit_re: &Regex) -> String {
    let collapsed = line.split_whitespace().collect::<Vec<_>>().join(" ");
    digit_re.replace_all(&collapsed, "#").to_lowercase()
}

pub fn strip_repeated_headers_footers(pages: &[String], rules: &SanitizerRules) -> Vec<String> {
    if !rules.headers_footers_enabled || pages.is_empty() {
        return pages.to_vec();
    }

    let normalized_pages: Vec<String> = pages.iter().map(|p| normalize_newlines(p)).collect();
    let page_lines: Vec<Vec<&str>> = normalized_pages
        .iter()
        .map(|p| p.split('\n').collect())
        .collect();

    let mut top_counts: HashMap<String, usize> = HashMap::new();
    let mut bottom_counts: HashMap<String, usize> = HashMap::new();

    for lines in &page_lines {
        let non_empty: Vec<&str> = lines
            .iter()
            .map(|ln| ln.trim())
            .filter(|ln| !ln.is_empty())
            .collect();

        let mut seen_top = HashSet::new();
        for &ln in non_empty.iter().take(rules.top_lines_window) {
            if ln.chars().count() <= rules.max_line_length {
                seen_top.insert(header_footer_key(ln, &rules.digit_norm_re));
            }
        }
        for k in seen_top {
            *top_counts.entry(k).or_insert(0) += 1;
        }

        let mut seen_bottom = HashSet::new();
        let bottom_start = non_empty.len().saturating_sub(rules.bottom_lines_window);
        for &ln in &non_empty[bottom_start..] {
            if ln.chars().count() <= rules.max_line_length {
                seen_bottom.insert(header_footer_key(ln, &rules.digit_norm_re));
            }
        }
        for k in seen_bottom {
            *bottom_counts.entry(k).or_insert(0) += 1;
        }
    }

    let num_pages = page_lines.len();
    let ratio_hits = ((num_pages as f64) * rules.min_page_ratio).ceil() as usize;
    let min_hits = rules.min_page_occurrences.max(ratio_hits);

    let repeated_top: HashSet<String> = if num_pages >= rules.min_page_occurrences {
        top_counts
            .into_iter()
            .filter_map(|(k, c)| (c >= min_hits).then_some(k))
            .collect()
    } else {
        HashSet::new()
    };
    let repeated_bottom: HashSet<String> = if num_pages >= rules.min_page_occurrences {
        bottom_counts
            .into_iter()
            .filter_map(|(k, c)| (c >= min_hits).then_some(k))
            .collect()
    } else {
        HashSet::new()
    };

    let mut cleaned_pages = Vec::with_capacity(num_pages);
    for lines in page_lines {
        let non_empty_indices: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(i, ln)| (!ln.trim().is_empty()).then_some(i))
            .collect();
        let top_zone: HashSet<usize> = non_empty_indices
            .iter()
            .take(rules.top_lines_window)
            .copied()
            .collect();
        let bottom_start = non_empty_indices.len().saturating_sub(rules.bottom_lines_window);
        let bottom_zone: HashSet<usize> = non_empty_indices[bottom_start..].iter().copied().collect();

        let mut kept = Vec::with_capacity(lines.len());
        for (idx, ln) in lines.into_iter().enumerate() {
            let stripped = ln.trim();
            if stripped.is_empty() {
                kept.push(ln);
                continue;
            }
            let key = header_footer_key(stripped, &rules.digit_norm_re);
            let in_top = top_zone.contains(&idx);
            let in_bottom = bottom_zone.contains(&idx);
            if in_top && repeated_top.contains(&key) {
                continue;
            }
            if in_bottom && repeated_bottom.contains(&key) {
                continue;
            }
            if (in_top || in_bottom) && rules.standalone_page_num_re.is_match(stripped) {
                continue;
            }
            kept.push(ln);
        }
        cleaned_pages.push(kept.join("\n"));
    }

    cleaned_pages
}

pub fn strip_email_noise(text: &str, rules: &SanitizerRules) -> String {
    if !rules.email_enabled {
        return text.to_string();
    }
    let normalized = normalize_newlines(text);
    let mut kept = Vec::new();
    for line in normalized.split('\n') {
        if rules.truncate_thread_res.iter().any(|re| re.is_match(line)) {
            break;
        }
        if rules.drop_header_re.is_match(line) {
            continue;
        }
        if rules.drop_quote_re.is_match(line) {
            continue;
        }
        kept.push(line);
    }
    kept.join("\n")
}

pub fn dehyphenate_line_wraps(text: &str, rules: &SanitizerRules) -> String {
    if !rules.dehyphenate_enabled {
        return text.to_string();
    }
    let normalized = normalize_newlines(text);
    rules
        .dehyphenate_re
        .replace_all(&normalized, |caps: &Captures| {
            let prefix = &caps[1];
            let suffix = &caps[2];
            if rules.preserve_prefixes.contains(&prefix.to_ascii_lowercase()) {
                format!("{prefix}-{suffix}")
            } else {
                format!("{prefix}{suffix}")
            }
        })
        .into_owned()
}

pub fn normalize_tables(text: &str, rules: &SanitizerRules) -> String {
    if !rules.tables_enabled {
        return text.to_string();
    }
    let normalized = normalize_newlines(text);
    let mut cleaned_lines = Vec::new();
    for raw_line in normalized.split('\n') {
        if rules.drop_border_re.is_match(raw_line) {
            continue;
        }
        let mut line = rules
            .dot_leader_re
            .replace_all(raw_line, rules.dot_leader_replacement.as_str())
            .into_owned();
        if line.contains('|') || line.contains('│') || line.contains('┃') {
            let stripped = rules.pipe_border_re.replace_all(&line, "").trim().to_string();
            if stripped.is_empty() {
                continue;
            }
            line = rules.pipe_sep_re.replace_all(&stripped, " | ").into_owned();
        } else if rules.column_gap_re.is_match(line.trim()) {
            let cells: Vec<&str> = rules
                .column_gap_re
                .split(line.trim())
                .map(str::trim)
                .filter(|c| !c.is_empty())
                .collect();
            line = cells.join(&rules.column_gap_replacement);
        }
        cleaned_lines.push(line);
    }
    cleaned_lines.join("\n")
}

pub fn collapse_whitespace(text: &str, rules: &SanitizerRules) -> String {
    if !rules.collapse_whitespace_enabled {
        return text.to_string();
    }
    let normalized = normalize_newlines(text);
    let no_trailing = rules.trailing_spaces_re.replace_all(&normalized, "");
    let collapsed = rules
        .excess_blank_lines_re
        .replace_all(&no_trailing, rules.excess_blank_lines_replacement.as_str());
    collapsed.trim().to_string()
}

pub fn sanitize_text(
    text: &str,
    pages: Option<&[String]>,
    rules: &SanitizerRules,
) -> SanitizeReport {
    let mut stages = Vec::with_capacity(5);
    let (raw_text, mut current) = if let Some(page_slice) = pages {
        let raw_joined = page_slice
            .iter()
            .map(|p| normalize_newlines(p))
            .collect::<Vec<_>>()
            .join("\n\n");
        let cleaned_pages = strip_repeated_headers_footers(page_slice, rules);
        let joined = cleaned_pages
            .into_iter()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let before = raw_joined.chars().count();
        let after = joined.chars().count();
        stages.push(StageDelta {
            stage: "strip_repeated_headers_footers",
            chars_before: before,
            chars_after: after,
            chars_removed: before.saturating_sub(after),
        });
        (raw_joined, joined)
    } else if text.contains('\u{000c}') {
        let split_pages: Vec<String> = text.split('\u{000c}').map(ToString::to_string).collect();
        let raw = normalize_newlines(text);
        let cleaned_pages = strip_repeated_headers_footers(&split_pages, rules);
        let joined = cleaned_pages
            .into_iter()
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect::<Vec<_>>()
            .join("\n\n");
        let before = raw.chars().count();
        let after = joined.chars().count();
        stages.push(StageDelta {
            stage: "strip_repeated_headers_footers",
            chars_before: before,
            chars_after: after,
            chars_removed: before.saturating_sub(after),
        });
        (raw, joined)
    } else {
        let raw = normalize_newlines(text);
        let single = strip_repeated_headers_footers(&[raw.clone()], rules)
            .into_iter()
            .next()
            .unwrap_or_default();
        let before = raw.chars().count();
        let after = single.chars().count();
        stages.push(StageDelta {
            stage: "strip_repeated_headers_footers",
            chars_before: before,
            chars_after: after,
            chars_removed: before.saturating_sub(after),
        });
        (raw, single)
    };

    let pipeline: [(&'static str, fn(&str, &SanitizerRules) -> String); 4] = [
        ("strip_email_noise", strip_email_noise),
        ("dehyphenate_line_wraps", dehyphenate_line_wraps),
        ("normalize_tables", normalize_tables),
        ("collapse_whitespace", collapse_whitespace),
    ];

    for (stage_name, step_fn) in pipeline {
        let before = current.chars().count();
        current = step_fn(&current, rules);
        let after = current.chars().count();
        stages.push(StageDelta {
            stage: stage_name,
            chars_before: before,
            chars_after: after,
            chars_removed: before.saturating_sub(after),
        });
    }

    SanitizeReport {
        raw_text,
        cleaned_text: current,
        stages,
    }
}
