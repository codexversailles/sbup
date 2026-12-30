use std::path::Path;

use sbup_contracts::{
    ALLOWED_ARCHIVE_EXTENSIONS, ALLOWED_AUDIO_EXTENSIONS, ALLOWED_CODE_DATA_EXTENSIONS,
    ALLOWED_DESIGN_3D_EXTENSIONS, ALLOWED_FONT_EXTENSIONS, ALLOWED_INSTALLER_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS, BaseCategory, RoutePlanV2, RouteSource,
};
use sbup_ntfs::{ResolveOptions, sanitize_filename_slug, validate_relative_path};

use crate::{RouterError, SortPreviewRow};

fn safe_nondoc_filename(old_path: &str, ext: &str, is_installer: bool) -> Result<String, RouterError> {
    let raw_name = Path::new(old_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("file");
    let stem = Path::new(raw_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("file")
        .trim()
        .trim_end_matches(|c: char| c == '.' || c == ' ');
    let candidate = format!("{stem}.{ext}");
    let clean_chars = candidate.chars().count() <= 125
        && candidate
            .chars()
            .next()
            .map(|c| c.is_alphanumeric() || c == '_')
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
    if clean_chars && validate_relative_path(&candidate, ResolveOptions::default()).is_ok() {
        return Ok(candidate);
    }
    if is_installer {
        let mut fallback_stem: String = stem
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' })
            .collect();
        while fallback_stem.contains("__") {
            fallback_stem = fallback_stem.replace("__", "_");
        }
        let trimmed = fallback_stem.trim_matches('_');
        let final_stem = if trimmed.is_empty() { "installer" } else { trimmed };
        let short_stem: String = final_stem.chars().take(72).collect();
        let out = format!("{short_stem}.{ext}");
        validate_relative_path(&out, ResolveOptions::default())?;
        return Ok(out);
    }
    let slug_txt = sanitize_filename_slug(stem, "txt", 72)
        .unwrap_or_else(|_| "item.txt".to_string());
    let base_stem = slug_txt.strip_suffix(".txt").unwrap_or("item");
    let out = format!("{base_stem}.{ext}");
    validate_relative_path(&out, ResolveOptions::default())?;
    Ok(out)
}

pub fn classify_nondoc_category(ext: &str, include_code_and_data: bool) -> Option<BaseCategory> {
    let clean = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    if ALLOWED_ARCHIVE_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::Archives)
    } else if ALLOWED_INSTALLER_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::Installers)
    } else if ALLOWED_AUDIO_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::Audio)
    } else if ALLOWED_VIDEO_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::Videos)
    } else if ALLOWED_DESIGN_3D_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::DesignAnd3d)
    } else if ALLOWED_FONT_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::Fonts)
    } else if include_code_and_data && ALLOWED_CODE_DATA_EXTENSIONS.contains(&clean.as_str()) {
        Some(BaseCategory::CodeAndData)
    } else {
        None
    }
}

pub fn route_nondoc_metadata_only(
    old_path: &str,
    ext: &str,
    max_year: i32,
    include_code_and_data: bool,
) -> Result<Option<SortPreviewRow>, RouterError> {
    let clean_ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    let Some(cat) = classify_nondoc_category(&clean_ext, include_code_and_data) else {
        return Ok(None);
    };
    let is_installer = cat == BaseCategory::Installers;
    let suggested_filename = safe_nondoc_filename(old_path, &clean_ext, is_installer)?;
    let target_folder = cat.default_folder().to_string();
    let plan = RoutePlanV2 {
        schema_version: "2.0.0".to_string(),
        base_category: cat,
        fine_category: None,
        iso_date: None,
        target_folder: target_folder.clone(),
        suggested_filename: suggested_filename.clone(),
        confidence: 0.99,
        needs_review: false,
        route_source: RouteSource::MetadataRule,
    };
    plan.validate(max_year)?;
    Ok(Some(SortPreviewRow {
        old_path: old_path.to_string(),
        proposed_path: format!("{target_folder}/{suggested_filename}"),
        plan,
        latency_ms: 0.01,
    }))
}
