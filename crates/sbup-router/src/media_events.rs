use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::Path;

use sbup_contracts::{BaseCategory, RoutePlanV2, RouteSource};
use sbup_extract::{MediaHeaderMeta, human_album_label_for_parent, is_raw_photo_ext, is_sidecar_ext};
use sbup_ntfs::{ResolveOptions, validate_relative_path};

use crate::nondoc::route_nondoc_metadata_only;
use crate::{REVIEW_FOLDER, RouterError, SortPreviewRow};

#[derive(Debug, Clone)]
pub struct MediaSortOptions {
    pub group_events: bool,
    pub event_gap_hours: u32,
    pub split_raw: bool,
    pub by_camera: bool,
    pub preserve_named_albums: bool,
    pub max_year: i32,
}

impl Default for MediaSortOptions {
    fn default() -> Self {
        Self {
            group_events: false,
            event_gap_hours: 4,
            split_raw: false,
            by_camera: false,
            preserve_named_albums: true,
            max_year: crate::current_utc_year(),
        }
    }
}

fn sanitize_camera_segment(make: &str, model: &str) -> Option<String> {
    let combined = if model.is_empty() {
        make.trim().to_string()
    } else if !make.is_empty()
        && !model
            .to_ascii_lowercase()
            .starts_with(&make.to_ascii_lowercase())
    {
        format!("{} {}", make.trim(), model.trim())
    } else {
        model.trim().to_string()
    };
    if combined.is_empty() {
        return None;
    }
    let mut seg: String = combined
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    while seg.contains("__") {
        seg = seg.replace("__", "_");
    }
    let clean = seg.trim_matches('_').to_string();
    if clean.len() < 2 {
        return None;
    }
    Some(clean.chars().take(36).collect())
}

fn preserve_media_filename(old_path: &str, ext: &str) -> Result<String, RouterError> {
    let raw_name = Path::new(old_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("media");
    let stem = Path::new(raw_name)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("media")
        .trim()
        .trim_end_matches(|c: char| c == '.' || c == ' ');
    let candidate = format!("{stem}.{ext}");
    let ok_chars = candidate.chars().count() <= 125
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
    if ok_chars && validate_relative_path(&candidate, ResolveOptions::default()).is_ok() {
        return Ok(candidate);
    }
    let mut clean_stem: String = stem
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
        .collect();
    while clean_stem.contains("__") {
        clean_stem = clean_stem.replace("__", "_");
    }
    let s = clean_stem.trim_matches('_');
    let final_stem = if s.is_empty() { "media" } else { s };
    let out = format!("{}.{ext}", final_stem.chars().take(72).collect::<String>());
    validate_relative_path(&out, ResolveOptions::default())?;
    Ok(out)
}

fn stem_group_key(rel_path: &str) -> (String, String) {
    let parent = rel_path
        .rsplit_once('/')
        .map(|(p, _)| p.to_ascii_lowercase())
        .unwrap_or_default();
    let stem = Path::new(rel_path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    (parent, stem)
}

fn media_priority(meta: &MediaHeaderMeta) -> u8 {
    if is_raw_photo_ext(&meta.ext) {
        4
    } else if meta.media_kind == "camera_photo" {
        3
    } else if meta.media_kind == "event_video" {
        2
    } else if !is_sidecar_ext(&meta.ext) {
        1
    } else {
        0
    }
}

pub fn route_media_batch(
    metas: &[MediaHeaderMeta],
    opts: &MediaSortOptions,
) -> Result<Vec<SortPreviewRow>, RouterError> {
    if metas.is_empty() {
        return Ok(Vec::new());
    }

    let mut groups: BTreeMap<(String, String), Vec<usize>> = BTreeMap::new();
    for (idx, m) in metas.iter().enumerate() {
        groups.entry(stem_group_key(&m.rel_path)).or_default().push(idx);
    }

    let mut anchor_for_item: Vec<usize> = (0..metas.len()).collect();
    let mut orphan_sidecar: Vec<bool> = vec![false; metas.len()];
    for indices in groups.values() {
        let mut best_idx = indices[0];
        let mut best_prio = media_priority(&metas[best_idx]);
        for &i in &indices[1..] {
            let p = media_priority(&metas[i]);
            if p > best_prio {
                best_prio = p;
                best_idx = i;
            }
        }
        if best_prio == 0 {
            for &i in indices {
                orphan_sidecar[i] = true;
            }
        } else {
            for &i in indices {
                anchor_for_item[i] = best_idx;
            }
        }
    }

    let mut event_anchors: Vec<usize> = Vec::new();
    for (idx, m) in metas.iter().enumerate() {
        let parent_rel = m.rel_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
        if anchor_for_item[idx] == idx
            && !orphan_sidecar[idx]
            && !is_already_sorted_photo_parent(parent_rel)
            && matches!(
                m.media_kind.as_str(),
                "camera_photo" | "raw_photo" | "event_video"
            )
        {
            event_anchors.push(idx);
        }
    }
    event_anchors.sort_by(|&a, &b| {
        metas[a]
            .capture_epoch_sec
            .unwrap_or(i64::MAX)
            .cmp(&metas[b].capture_epoch_sec.unwrap_or(i64::MAX))
            .then_with(|| metas[a].rel_path.cmp(&metas[b].rel_path))
    });

    let gap_secs = (opts.event_gap_hours.max(1) as i64) * 3600;
    let mut session_folder_by_anchor: HashMap<usize, String> = HashMap::new();

    if opts.group_events {
        let mut sessions: Vec<(String, Vec<usize>)> = Vec::new();
        let mut prev_ts: Option<i64> = None;
        for &anc in &event_anchors {
            let iso = metas[anc]
                .iso_date
                .clone()
                .unwrap_or_else(|| "undated".to_string());
            if let Some(ts) = metas[anc].capture_epoch_sec {
                let start_new = match prev_ts {
                    Some(p) => (ts - p).abs() > gap_secs,
                    None => true,
                };
                if start_new || sessions.is_empty() {
                    sessions.push((iso, vec![anc]));
                } else if let Some(last) = sessions.last_mut() {
                    last.1.push(anc);
                }
                prev_ts = Some(ts);
            } else {
                sessions.push((iso, vec![anc]));
            }
        }

        let mut per_date_counter: HashMap<String, usize> = HashMap::new();
        for (start_iso, members) in sessions {
            if start_iso == "undated" {
                for anc in members {
                    session_folder_by_anchor.insert(anc, "Photos/Undated".to_string());
                }
                continue;
            }
            let year = &start_iso[0..4];
            let seq = {
                let e = per_date_counter.entry(start_iso.clone()).or_insert(0);
                *e += 1;
                *e
            };
            let folder = format!("Photos/{year}/{start_iso}_Event_{seq:02}");
            for anc in members {
                session_folder_by_anchor.insert(anc, folder.clone());
            }
        }
    }

    let mut rows: Vec<SortPreviewRow> = Vec::with_capacity(metas.len());
    for (idx, m) in metas.iter().enumerate() {
        if orphan_sidecar[idx] {
            let fname = preserve_media_filename(&m.rel_path, &m.ext)?;
            let plan = RoutePlanV2 {
                schema_version: "2.0.0".to_string(),
                base_category: BaseCategory::Other,
                fine_category: None,
                iso_date: None,
                target_folder: REVIEW_FOLDER.to_string(),
                suggested_filename: fname.clone(),
                confidence: 0.0,
                needs_review: true,
                route_source: RouteSource::ReviewFallback,
            };
            plan.validate(opts.max_year)?;
            rows.push(SortPreviewRow {
                old_path: m.rel_path.clone(),
                proposed_path: format!("{REVIEW_FOLDER}/{fname}"),
                plan,
                latency_ms: 0.05,
            });
            continue;
        }

        let anc = &metas[anchor_for_item[idx]];
        if anc.media_kind == "generic_video" {
            if let Some(vrow) = route_nondoc_metadata_only(&m.rel_path, &m.ext, opts.max_year, false)? {
                rows.push(vrow);
                continue;
            }
        }

        let iso_opt = anc
            .iso_date
            .clone()
            .filter(|d| sbup_contracts::is_valid_iso_date(d, opts.max_year));
        let conf = match anc.date_source.as_str() {
            "exif" | "video_track" => 0.98,
            "filename" => 0.93,
            "folder_hint" => 0.88,
            "file_mtime" => 0.82,
            _ => 0.76,
        };

        let (base_cat, mut target_folder) = match anc.media_kind.as_str() {
            "screenshot" => {
                let fld = if let Some(ref iso) = iso_opt {
                    format!("Screenshots/{}/{}", &iso[0..4], &iso[0..7])
                } else {
                    "Screenshots/Undated".to_string()
                };
                (BaseCategory::Screenshots, fld)
            }
            "saved_image" => {
                let fld = if let Some(ref iso) = iso_opt {
                    format!("Saved_Images/{}", &iso[0..7])
                } else {
                    "Saved_Images/Undated".to_string()
                };
                (BaseCategory::SavedImages, fld)
            }
            _ => {
                let parent_rel = m.rel_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");
                let fld = if is_already_sorted_photo_parent(parent_rel) {
                    parent_rel.to_string()
                } else {
                    let named_album = if opts.preserve_named_albums {
                        human_album_label_for_parent(parent_rel)
                    } else {
                        None
                    };
                    if let Some(album) = named_album {
                        if let Some(ref iso) = iso_opt {
                            format!("Photos/{}/{} - {}", &iso[0..4], iso, album)
                        } else {
                            format!("Photos/Undated/{album}")
                        }
                    } else if opts.group_events {
                        session_folder_by_anchor
                            .get(&anchor_for_item[idx])
                            .cloned()
                            .unwrap_or_else(|| "Photos/Undated".to_string())
                    } else if let Some(ref iso) = iso_opt {
                        format!("Photos/{}/{}", &iso[0..4], iso)
                    } else {
                        "Photos/Undated".to_string()
                    }
                };
                (BaseCategory::PhotosEvents, fld)
            }
        };

        if base_cat == BaseCategory::PhotosEvents
            && !is_already_sorted_photo_parent(
                m.rel_path.rsplit_once('/').map(|(p, _)| p).unwrap_or(""),
            )
        {
            if opts.by_camera {
                if let Some(cam_seg) = sanitize_camera_segment(&anc.camera_make, &anc.camera_model)
                {
                    target_folder = format!("{target_folder}/{cam_seg}");
                }
            }
            if opts.split_raw {
                let sub = if is_raw_photo_ext(&m.ext) || is_sidecar_ext(&m.ext) {
                    "RAW"
                } else if m.media_kind == "event_video" {
                    "Videos"
                } else {
                    "JPG"
                };
                target_folder = format!("{target_folder}/{sub}");
            }
        }

        let clean_folder = validate_relative_path(&target_folder, ResolveOptions::default())
            .unwrap_or_else(|_| base_cat.default_folder().to_string());
        let suggested_filename = preserve_media_filename(&m.rel_path, &m.ext)?;

        let plan = RoutePlanV2 {
            schema_version: "2.0.0".to_string(),
            base_category: base_cat,
            fine_category: None,
            iso_date: iso_opt,
            target_folder: clean_folder.clone(),
            suggested_filename: suggested_filename.clone(),
            confidence: conf,
            needs_review: false,
            route_source: RouteSource::MediaExif,
        };
        plan.validate(opts.max_year)?;
        rows.push(SortPreviewRow {
            old_path: m.rel_path.clone(),
            proposed_path: format!("{clean_folder}/{suggested_filename}"),
            plan,
            latency_ms: 0.08,
        });
    }

    Ok(rows)
}

fn is_already_sorted_photo_parent(parent_rel: &str) -> bool {
    let lower = parent_rel.to_ascii_lowercase();
    if !lower.starts_with("photos/") {
        return false;
    }
    lower.split('/').any(|seg| {
        let bytes = seg.as_bytes();
        bytes.len() >= 10
            && bytes[0..4].iter().all(|b| b.is_ascii_digit())
            && bytes[4] == b'-'
            && bytes[5..7].iter().all(|b| b.is_ascii_digit())
            && bytes[7] == b'-'
            && bytes[8..10].iter().all(|b| b.is_ascii_digit())
            && (bytes.len() == 10
                || seg[10..].starts_with("_event_")
                || seg[10..].starts_with(" - "))
    })
}

pub fn disambiguate_rows_lockstep(
    rows: &mut [SortPreviewRow],
    occupied_rel_paths: &HashSet<String>,
) {
    let mut used: HashSet<String> = occupied_rel_paths
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();

    let mut group_order: Vec<(String, String)> = Vec::new();
    let mut group_map: HashMap<(String, String), Vec<usize>> = HashMap::new();
    for (idx, r) in rows.iter().enumerate() {
        if r.old_path.eq_ignore_ascii_case(&r.proposed_path) {
            used.insert(r.old_path.to_ascii_lowercase());
            continue;
        }
        let ext = Path::new(&r.old_path)
            .extension()
            .and_then(|e| e.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        let is_pairable = is_raw_photo_ext(&ext)
            || is_sidecar_ext(&ext)
            || matches!(ext.as_str(), "jpg" | "jpeg" | "heic" | "heif" | "png");
        let key = if is_pairable && r.plan.route_source == RouteSource::MediaExif {
            stem_group_key(&r.old_path)
        } else {
            (format!("__single_{idx}"), String::new())
        };
        if !group_map.contains_key(&key) {
            group_order.push(key.clone());
        }
        group_map.entry(key).or_default().push(idx);
    }

    for key in group_order {
        let Some(indices) = group_map.get(&key) else {
            continue;
        };
        let parts: Vec<(String, String)> = indices
            .iter()
            .map(|&i| {
                rows[i]
                    .plan
                    .suggested_filename
                    .rsplit_once('.')
                    .map(|(s, e)| (s.to_string(), e.to_string()))
                    .unwrap_or_else(|| (rows[i].plan.suggested_filename.clone(), "dat".to_string()))
            })
            .collect();

        let mut suffix_n = 1usize;
        loop {
            let mut trial_names: Vec<(String, String)> = Vec::with_capacity(indices.len());
            let mut collision = false;
            let mut batch_seen: HashSet<String> = HashSet::new();
            for (pos, &i) in indices.iter().enumerate() {
                let (ref stem, ref ext) = parts[pos];
                let fname = if suffix_n == 1 {
                    format!("{stem}.{ext}")
                } else {
                    let trimmed: String = stem.chars().take(68).collect();
                    format!("{trimmed}_{suffix_n}.{ext}")
                };
                let cand = format!("{}/{fname}", rows[i].plan.target_folder);
                let cand_lower = cand.to_ascii_lowercase();
                if used.contains(&cand_lower) || !batch_seen.insert(cand_lower) {
                    collision = true;
                    break;
                }
                trial_names.push((fname, cand));
            }
            if !collision {
                for (pos, &i) in indices.iter().enumerate() {
                    let (ref fname, ref cand) = trial_names[pos];
                    rows[i].plan.suggested_filename = fname.clone();
                    rows[i].proposed_path = cand.clone();
                    used.insert(cand.to_ascii_lowercase());
                }
                break;
            }
            suffix_n += 1;
        }
    }
}
