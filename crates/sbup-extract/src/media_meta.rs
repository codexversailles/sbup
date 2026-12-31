use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

use nom_exif::{
    EntryValue, Exif, ExifTag, MediaKind, MediaParser, MediaSource, TrackInfo, TrackInfoTag,
};
use regex::Regex;
use sbup_contracts::{ALLOWED_PHOTO_RAW_EXTENSIONS, ALLOWED_SIDECAR_EXTENSIONS};
use serde::{Deserialize, Serialize};

use crate::normalize_ext;

const RASTER_PHOTO_EXTS: &[&str] = &[
    "jpg", "jpeg", "png", "webp", "tif", "tiff", "bmp", "heic", "heif", "avif",
];

const EVENT_VIDEO_EXTS: &[&str] = &["mp4", "mov", "3gp", "m4v", "mts", "m2ts"];

const GENERIC_ALBUM_NAMES: &[&str] = &[
    "dcim",
    "camera",
    "camera roll",
    "100apple",
    "100andro",
    "100msdcf",
    "100canon",
    "100nikon",
    "100fuji",
    "photos",
    "pictures",
    "images",
    "screenshots",
    "saved pictures",
    "downloads",
    "inbox",
    "unsorted",
    "new folder",
    "temp",
    "tmp",
    "export",
    "exports",
    "originals",
    "raw",
    "jpg",
    "jpeg",
    "sd_dump",
    "sd card",
    "sdcard",
    "card_dump",
    "import",
    "imports",
    "deleted",
    "trash",
    "recycle",
    "recycled",
    "bin",
    "misc",
    "backup",
    "backups",
    "old",
    "converted",
    "output",
    "outputs",
    "raws",
    "originals_backup",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MediaHeaderMeta {
    pub rel_path: String,
    pub ext: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub capture_epoch_sec: Option<i64>,
    pub iso_date: Option<String>,
    pub date_source: String,
    pub camera_make: String,
    pub camera_model: String,
    pub width: u32,
    pub height: u32,
    pub media_kind: String,
}

pub fn is_raw_photo_ext(ext: &str) -> bool {
    let c = normalize_ext(ext);
    matches!(
        c.as_str(),
        "cr2" | "cr3" | "nef" | "nrw" | "arw" | "srf" | "dng" | "raf" | "orf" | "rw2" | "pef" | "iiq"
    )
}

pub fn is_photo_or_raw_ext(ext: &str) -> bool {
    let c = normalize_ext(ext);
    RASTER_PHOTO_EXTS.contains(&c.as_str()) || ALLOWED_PHOTO_RAW_EXTENSIONS.contains(&c.as_str())
}

pub fn is_sidecar_ext(ext: &str) -> bool {
    let c = normalize_ext(ext);
    ALLOWED_SIDECAR_EXTENSIONS.contains(&c.as_str())
}

pub fn is_event_video_ext(ext: &str) -> bool {
    let c = normalize_ext(ext);
    EVENT_VIDEO_EXTS.contains(&c.as_str())
}

pub fn is_media_lane_candidate_ext(ext: &str) -> bool {
    is_photo_or_raw_ext(ext) || is_sidecar_ext(ext) || is_event_video_ext(ext)
}

fn entry_as_text(v: &EntryValue) -> Option<String> {
    match v {
        EntryValue::Text(s) => {
            let clean = s.trim_matches(|c: char| c == '\0' || c.is_whitespace()).to_string();
            (!clean.is_empty()).then_some(clean)
        }
        _ => None,
    }
}

fn entry_as_u32(v: &EntryValue) -> Option<u32> {
    match v {
        EntryValue::U8(n) => Some(*n as u32),
        EntryValue::U16(n) => Some(*n as u32),
        EntryValue::U32(n) => Some(*n),
        EntryValue::U64(n) => u32::try_from(*n).ok(),
        EntryValue::I32(n) if *n > 0 => Some(*n as u32),
        _ => None,
    }
}

pub fn is_bogus_media_date(iso: &str, date_source: &str) -> bool {
    if matches!(
        iso,
        "1970-01-01" | "1980-01-01" | "2000-01-01" | "2002-12-08"
    ) {
        return true;
    }
    if iso < "1985-01-01" {
        return true;
    }
    date_source == "file_mtime" && iso < "1990-01-01"
}

fn entry_as_timestamp_and_iso(v: &EntryValue, max_year: i32) -> Option<(i64, String)> {
    let (epoch, iso, year) = match v {
        EntryValue::DateTime(dt) => (
            dt.timestamp(),
            dt.format("%Y-%m-%d").to_string(),
            dt.format("%Y").to_string().parse::<i32>().ok()?,
        ),
        EntryValue::NaiveDateTime(ndt) => (
            ndt.and_utc().timestamp(),
            ndt.format("%Y-%m-%d").to_string(),
            ndt.format("%Y").to_string().parse::<i32>().ok()?,
        ),
        EntryValue::Text(s) => parse_exif_text_datetime(s)?,
        _ => return None,
    };
    if year < 1985 || year > max_year + 1 || is_bogus_media_date(&iso, "exif") {
        return None;
    }
    Some((epoch, iso))
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let m = month as i64;
    let d = day as i64;
    let y = year - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = m + if m > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i32, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year as i32, m as u32, d as u32)
}

fn ymd_hms_to_epoch(y: i32, m: u32, d: u32, hh: u32, mm: u32, ss: u32) -> Option<(i64, String)> {
    if !(1980..=2100).contains(&y)
        || !(1..=12).contains(&m)
        || !(1..=31).contains(&d)
        || hh > 23
        || mm > 59
        || ss > 59
    {
        return None;
    }
    let days = days_from_civil(y as i64, m, d);
    let epoch = days * 86_400 + (hh as i64) * 3600 + (mm as i64) * 60 + (ss as i64);
    Some((epoch, format!("{y:04}-{m:02}-{d:02}")))
}

fn parse_exif_text_datetime(s: &str) -> Option<(i64, String, i32)> {
    static RE: OnceLock<Regex> = OnceLock::new();
    let re = RE.get_or_init(|| {
        Regex::new(r"((?:19|20)\d{2})[:\-/](\d{2})[:\-/](\d{2})(?:[ T](\d{2}):(\d{2}):(\d{2}))?")
            .expect("exif_dt_re")
    });
    let caps = re.captures(s.trim())?;
    let y: i32 = caps.get(1)?.as_str().parse().ok()?;
    let m: u32 = caps.get(2)?.as_str().parse().ok()?;
    let d: u32 = caps.get(3)?.as_str().parse().ok()?;
    let hh: u32 = caps.get(4).and_then(|v| v.as_str().parse().ok()).unwrap_or(12);
    let mm: u32 = caps.get(5).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
    let ss: u32 = caps.get(6).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
    let (epoch, iso) = ymd_hms_to_epoch(y, m, d, hh, mm, ss)?;
    Some((epoch, iso, y))
}

pub fn parse_filename_timestamp(name: &str, max_year: i32) -> Option<(i64, String)> {
    static COMPACT_RE: OnceLock<Regex> = OnceLock::new();
    static SEP_RE: OnceLock<Regex> = OnceLock::new();
    static US_MDY_RE: OnceLock<Regex> = OnceLock::new();

    let compact = COMPACT_RE.get_or_init(|| {
        Regex::new(r"(?:^|[^0-9])((?:19|20)\d{2})(0[1-9]|1[0-2])(0[1-9]|[12]\d|3[01])(?:[_T\- ]?([01]\d|2[0-3])([0-5]\d)([0-5]\d))?(?:$|[^0-9])")
            .expect("compact_ts_re")
    });
    if let Some(c) = compact.captures(name) {
        let y: i32 = c.get(1)?.as_str().parse().ok()?;
        if y <= max_year {
            let m: u32 = c.get(2)?.as_str().parse().ok()?;
            let d: u32 = c.get(3)?.as_str().parse().ok()?;
            let hh: u32 = c.get(4).and_then(|v| v.as_str().parse().ok()).unwrap_or(12);
            let mm: u32 = c.get(5).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
            let ss: u32 = c.get(6).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
            if let Some(res) = ymd_hms_to_epoch(y, m, d, hh, mm, ss) {
                return Some(res);
            }
        }
    }

    let sep = SEP_RE.get_or_init(|| {
        Regex::new(r"(?:^|[^0-9])((?:19|20)\d{2})[\-_](0[1-9]|1[0-2])[\-_](0[1-9]|[12]\d|3[01])(?:[ T_\-@]+(?:at[ _])?([01]\d|2[0-3])[.:\-_]([0-5]\d)[.:\-_]([0-5]\d))?")
            .expect("sep_ts_re")
    });
    if let Some(c) = sep.captures(name) {
        let y: i32 = c.get(1)?.as_str().parse().ok()?;
        if y <= max_year {
            let m: u32 = c.get(2)?.as_str().parse().ok()?;
            let d: u32 = c.get(3)?.as_str().parse().ok()?;
            let hh: u32 = c.get(4).and_then(|v| v.as_str().parse().ok()).unwrap_or(12);
            let mm: u32 = c.get(5).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
            let ss: u32 = c.get(6).and_then(|v| v.as_str().parse().ok()).unwrap_or(0);
            if let Some(res) = ymd_hms_to_epoch(y, m, d, hh, mm, ss) {
                return Some(res);
            }
        }
    }

    let mdy = US_MDY_RE.get_or_init(|| {
        Regex::new(r"(?:^|[^0-9])(0?[1-9]|1[0-2])[\-_](0?[1-9]|[12]\d|3[01])[\-_]((?:19|20)\d{2})(?:$|[^0-9])")
            .expect("us_mdy_re")
    });
    if let Some(c) = mdy.captures(name) {
        let m: u32 = c.get(1)?.as_str().parse().ok()?;
        let d: u32 = c.get(2)?.as_str().parse().ok()?;
        let y: i32 = c.get(3)?.as_str().parse().ok()?;
        if y <= max_year {
            if let Some(res) = ymd_hms_to_epoch(y, m, d, 12, 0, 0) {
                return Some(res);
            }
        }
    }

    None
}

pub fn human_album_label_for_parent(parent_rel: &str) -> Option<String> {
    static EVENT_SEG_RE: OnceLock<Regex> = OnceLock::new();
    static DATED_ALBUM_RE: OnceLock<Regex> = OnceLock::new();

    let raw_last = parent_rel.rsplit('/').next().unwrap_or(parent_rel).trim();
    if raw_last.is_empty() {
        return None;
    }
    let event_re = EVENT_SEG_RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:19|20)\d{2}-\d{2}-\d{2}(?:_event_\d+)?$").expect("event_seg_re")
    });
    if event_re.is_match(raw_last) {
        return None;
    }
    let dated_album_re = DATED_ALBUM_RE.get_or_init(|| {
        Regex::new(r"^(?:19|20)\d{2}-\d{2}-\d{2}\s+-\s+(.+)$").expect("dated_album_re")
    });
    let last_seg = dated_album_re
        .captures(raw_last)
        .and_then(|c| c.get(1).map(|m| m.as_str().trim()))
        .unwrap_or(raw_last);
    let lower = last_seg.to_ascii_lowercase();
    if GENERIC_ALBUM_NAMES.contains(&lower.as_str())
        || matches!(lower.as_str(), "raw" | "jpg" | "jpeg" | "videos" | "undated")
        || lower.starts_with("drive-download-")
        || lower.starts_with("onedrive_")
        || lower.starts_with("icloud")
        || lower.starts_with("whatsapp")
        || lower.starts_with("new folder (")
        || (last_seg.len() == 8 && last_seg[..3].chars().all(|c| c.is_ascii_digit()))
    {
        return None;
    }
    let alpha = last_seg.chars().filter(|c| c.is_alphabetic()).count();
    if alpha < 3 {
        return None;
    }
    let cleaned: String = last_seg
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || matches!(c, ' ' | '_' | '-') {
                c
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    if cleaned.len() < 3 || cleaned.len() > 48 {
        return None;
    }
    Some(cleaned)
}

fn quick_raster_dimensions(path: &Path, ext: &str) -> (u32, u32) {
    let Ok(mut f) = File::open(path) else {
        return (0, 0);
    };
    if ext == "png" {
        let mut hdr = [0u8; 24];
        if f.read_exact(&mut hdr).is_ok() && &hdr[0..8] == b"\x89PNG\r\n\x1a\n" && &hdr[12..16] == b"IHDR" {
            let w = u32::from_be_bytes([hdr[16], hdr[17], hdr[18], hdr[19]]);
            let h = u32::from_be_bytes([hdr[20], hdr[21], hdr[22], hdr[23]]);
            return (w, h);
        }
    }
    (0, 0)
}

fn extract_from_exif(exif: &Exif, max_year: i32) -> (Option<(i64, String)>, String, String, u32, u32) {
    let dt = exif
        .get(ExifTag::DateTimeOriginal)
        .and_then(|v| entry_as_timestamp_and_iso(v, max_year))
        .or_else(|| {
            exif.get(ExifTag::CreateDate)
                .and_then(|v| entry_as_timestamp_and_iso(v, max_year))
        })
        .or_else(|| {
            exif.get(ExifTag::ModifyDate)
                .and_then(|v| entry_as_timestamp_and_iso(v, max_year))
        });
    let make = exif
        .get(ExifTag::Make)
        .and_then(entry_as_text)
        .unwrap_or_default();
    let model = exif
        .get(ExifTag::Model)
        .and_then(entry_as_text)
        .unwrap_or_default();
    let width = exif
        .get(ExifTag::ExifImageWidth)
        .and_then(entry_as_u32)
        .or_else(|| exif.get(ExifTag::ImageWidth).and_then(entry_as_u32))
        .unwrap_or(0);
    let height = exif
        .get(ExifTag::ExifImageHeight)
        .and_then(entry_as_u32)
        .or_else(|| exif.get(ExifTag::ImageHeight).and_then(entry_as_u32))
        .unwrap_or(0);
    (dt, make, model, width, height)
}

fn extract_from_track(track: &TrackInfo, max_year: i32) -> (Option<(i64, String)>, String, String, u32, u32) {
    let dt = track
        .get(TrackInfoTag::CreateDate)
        .and_then(|v| entry_as_timestamp_and_iso(v, max_year));
    let make = track
        .get(TrackInfoTag::Make)
        .and_then(entry_as_text)
        .unwrap_or_default();
    let model = track
        .get(TrackInfoTag::Model)
        .and_then(entry_as_text)
        .unwrap_or_default();
    let width = track
        .get(TrackInfoTag::Width)
        .and_then(entry_as_u32)
        .unwrap_or(0);
    let height = track
        .get(TrackInfoTag::Height)
        .and_then(entry_as_u32)
        .unwrap_or(0);
    (dt, make, model, width, height)
}

fn is_common_screen_resolution(w: u32, h: u32) -> bool {
    let (lo, hi) = if w <= h { (w, h) } else { (h, w) };
    matches!(
        (lo, hi),
        (720, 1280)
            | (768, 1366)
            | (900, 1440)
            | (900, 1600)
            | (1080, 1920)
            | (1080, 2340)
            | (1080, 2400)
            | (1170, 2532)
            | (1179, 2556)
            | (1200, 1920)
            | (1284, 2778)
            | (1290, 2796)
            | (1440, 2560)
            | (1440, 3440)
            | (1600, 2560)
            | (2160, 3840)
    )
}

fn has_timestamp_or_screen_png_cue(file_name: &str) -> bool {
    if file_name.contains("screen")
        || file_name.starts_with("image")
        || file_name.starts_with("clipboard")
    {
        return true;
    }
    let bytes = file_name.as_bytes();
    let starts_iso_date = bytes.len() >= 10
        && bytes[0..4].iter().all(|b| b.is_ascii_digit())
        && matches!(bytes[4], b'-' | b'_')
        && bytes[5..7].iter().all(|b| b.is_ascii_digit())
        && matches!(bytes[7], b'-' | b'_')
        && bytes[8..10].iter().all(|b| b.is_ascii_digit());
    let starts_compact_date = bytes.len() >= 9
        && bytes[0..8].iter().all(|b| b.is_ascii_digit())
        && matches!(bytes[8], b'_' | b'-' | b' ');
    starts_iso_date || starts_compact_date
}

pub fn classify_media_kind(
    rel_path: &str,
    ext: &str,
    make: &str,
    model: &str,
    width: u32,
    height: u32,
    in_photo_album_dir: bool,
) -> String {
    if is_sidecar_ext(ext) {
        return "sidecar".to_string();
    }
    let file_name = Path::new(rel_path)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(rel_path)
        .to_ascii_lowercase();
    let parent_last = rel_path
        .rsplit_once('/')
        .map(|(p, _)| p.rsplit('/').next().unwrap_or(p).to_ascii_lowercase())
        .unwrap_or_default();

    if is_event_video_ext(ext) {
        let movie_release_noise = file_name.contains("1080p")
            || file_name.contains("720p")
            || file_name.contains("2160p")
            || file_name.contains("web-dl")
            || file_name.contains("webrip")
            || file_name.contains("bluray")
            || file_name.contains("x264")
            || file_name.contains("x265");
        let camera_named = file_name.starts_with("vid_")
            || file_name.starts_with("pxl_")
            || file_name.starts_with("img_")
            || file_name.starts_with("dsc")
            || file_name.starts_with("mvi_")
            || file_name.starts_with("dji_")
            || file_name.starts_with("gx0")
            || file_name.starts_with("gh0");
        if !movie_release_noise && (!make.is_empty() || !model.is_empty() || camera_named || in_photo_album_dir) {
            return "event_video".to_string();
        }
        return "generic_video".to_string();
    }

    if is_raw_photo_ext(ext) {
        return "raw_photo".to_string();
    }

    let screenshot_named = file_name.starts_with("screenshot")
        || file_name.contains("screenshot")
        || file_name.contains("screen shot")
        || file_name.contains("screen_shot")
        || file_name.starts_with("snip")
        || file_name.starts_with("capture")
        || file_name.starts_with("vlcsnap")
        || file_name.starts_with("bandicam")
        || file_name.starts_with("greenshot")
        || file_name.starts_with("sharex")
        || file_name.starts_with("lightshot")
        || file_name.starts_with("ss_")
        || file_name.starts_with("ss-")
        || matches!(parent_last.as_str(), "screenshots" | "captures");
    if screenshot_named
        || (ext == "png"
            && make.is_empty()
            && model.is_empty()
            && is_common_screen_resolution(width, height)
            && has_timestamp_or_screen_png_cue(&file_name))
    {
        return "screenshot".to_string();
    }

    let camera_named = file_name.starts_with("img_")
        || file_name.starts_with("dsc")
        || file_name.starts_with("pxl_")
        || file_name.starts_with("mvimg_")
        || file_name.starts_with("dji_")
        || file_name.starts_with("_dsc")
        || file_name.starts_with("_mg_");
    if !make.is_empty() || !model.is_empty() || in_photo_album_dir || (camera_named && matches!(ext, "jpg" | "jpeg" | "heic" | "heif")) {
        return "camera_photo".to_string();
    }

    "saved_image".to_string()
}

pub struct MediaHeaderReader {
    parser: MediaParser,
}

impl Default for MediaHeaderReader {
    fn default() -> Self {
        Self::new()
    }
}

impl MediaHeaderReader {
    pub fn new() -> Self {
        Self {
            parser: MediaParser::new(),
        }
    }

    pub fn read_header(
        &mut self,
        abs_path: &Path,
        rel_path: &str,
        size_bytes: u64,
        mtime_ns: i64,
        in_photo_album_dir: bool,
        max_year: i32,
    ) -> MediaHeaderMeta {
        let ext = abs_path
            .extension()
            .and_then(|e| e.to_str())
            .map(normalize_ext)
            .unwrap_or_default();

        let mut embedded_dt: Option<(i64, String)> = None;
        let mut date_source = String::new();
        let mut make = String::new();
        let mut model = String::new();
        let mut width = 0u32;
        let mut height = 0u32;

        if size_bytes > 0 && !is_sidecar_ext(&ext) {
            let skip_corrupt_jpeg = if ext == "jpg" || ext == "jpeg" {
                let mut hdr = [0u8; 2];
                size_bytes < 16
                    || File::open(abs_path)
                        .and_then(|mut f| std::io::Read::read_exact(&mut f, &mut hdr))
                        .is_err()
                    || hdr != [0xFF, 0xD8]
            } else {
                false
            };
            if !skip_corrupt_jpeg {
                if let Ok(file) = File::open(abs_path) {
                    if let Ok(ms) = MediaSource::seekable(file) {
                        match ms.kind() {
                            MediaKind::Image => {
                                if let Ok(iter) = self.parser.parse_exif(ms) {
                                    let exif: Exif = iter.into();
                                    let (dt, mk, md, w, h) = extract_from_exif(&exif, max_year);
                                    if dt.is_some() {
                                        embedded_dt = dt;
                                        date_source = "exif".to_string();
                                    }
                                    make = mk;
                                    model = md;
                                    width = w;
                                    height = h;
                                }
                            }
                            MediaKind::Track => {
                                if let Ok(track) = self.parser.parse_track(ms) {
                                    let (dt, mk, md, w, h) = extract_from_track(&track, max_year);
                                    if dt.is_some() {
                                        embedded_dt = dt;
                                        date_source = "video_track".to_string();
                                    }
                                    make = mk;
                                    model = md;
                                    width = w;
                                    height = h;
                                }
                            }
                        }
                    }
                }
            }
        }

        if width == 0 && height == 0 && ext == "png" {
            let (w, h) = quick_raster_dimensions(abs_path, &ext);
            width = w;
            height = h;
        }

        let file_name = Path::new(rel_path)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(rel_path);
        let parent_rel = rel_path.rsplit_once('/').map(|(p, _)| p).unwrap_or("");

        if embedded_dt.is_none() {
            if let Some(ts) = parse_filename_timestamp(file_name, max_year) {
                embedded_dt = Some(ts);
                date_source = "filename".to_string();
            } else if !parent_rel.is_empty() {
                if let Some(ts) = parse_filename_timestamp(parent_rel, max_year) {
                    embedded_dt = Some(ts);
                    date_source = "folder_hint".to_string();
                }
            }
        }

        if embedded_dt.is_none() && mtime_ns > 0 {
            let secs = mtime_ns / 1_000_000_000;
            let days = secs.div_euclid(86_400);
            let (y, m, d) = civil_from_days(days);
            if (1990..=max_year + 1).contains(&y) {
                let iso = format!("{y:04}-{m:02}-{d:02}");
                if !is_bogus_media_date(&iso, "file_mtime") {
                    embedded_dt = Some((secs, iso));
                    date_source = "file_mtime".to_string();
                }
            }
        }

        if date_source.is_empty() {
            date_source = "undated".to_string();
        }

        let media_kind = classify_media_kind(
            rel_path,
            &ext,
            &make,
            &model,
            width,
            height,
            in_photo_album_dir,
        );

        MediaHeaderMeta {
            rel_path: rel_path.to_string(),
            ext,
            size_bytes,
            mtime_ns,
            capture_epoch_sec: embedded_dt.as_ref().map(|v| v.0),
            iso_date: embedded_dt.map(|v| v.1),
            date_source,
            camera_make: make,
            camera_model: model,
            width,
            height,
            media_kind,
        }
    }
}
