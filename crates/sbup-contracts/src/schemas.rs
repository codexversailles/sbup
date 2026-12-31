use serde::{Deserialize, Serialize};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum SchemaError {
    #[error("invalid slot id: {0}")]
    InvalidSlot(String),
    #[error("missing destination folder (folder_slot or new_folder required)")]
    MissingDestination,
    #[error("invalid iso date: {0}")]
    InvalidIsoDate(String),
    #[error("disallowed file extension: {0}")]
    DisallowedExtension(String),
    #[error("invalid confidence score: {0}")]
    InvalidConfidence(f32),
    #[error("invalid sha256 hex: {0}")]
    InvalidHash(String),
    #[error("invalid action argument: {0}")]
    InvalidArgument(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BaseCategory {
    FinanceReceipts,
    FormsApplications,
    LettersMemos,
    EmailsMessages,
    ReportsAcademic,
    SpecsManuals,
    SlidesMedia,
    ResumesProfiles,
    PhotosEvents,
    Screenshots,
    SavedImages,
    Videos,
    Audio,
    Archives,
    Installers,
    DesignAnd3d,
    Fonts,
    CodeAndData,
    PersonalFolder,
    Other,
}

impl BaseCategory {
    pub fn from_rvl16(label: &str) -> Self {
        match label {
            "invoice" | "budget" => Self::FinanceReceipts,
            "form" | "questionnaire" => Self::FormsApplications,
            "letter" | "memo" | "handwritten" | "file_folder" => Self::LettersMemos,
            "email" => Self::EmailsMessages,
            "scientific_report" | "scientific_publication" => Self::ReportsAcademic,
            "specification" => Self::SpecsManuals,
            "presentation" | "news_article" | "advertisement" => Self::SlidesMedia,
            "resume" => Self::ResumesProfiles,
            _ => Self::Other,
        }
    }

    pub fn default_folder(self) -> &'static str {
        match self {
            Self::FinanceReceipts => "Finance",
            Self::FormsApplications => "Forms",
            Self::LettersMemos => "Letters_and_Memos",
            Self::EmailsMessages => "Emails",
            Self::ReportsAcademic => "Reports_and_School",
            Self::SpecsManuals => "Specs_and_Manuals",
            Self::SlidesMedia => "Slides_and_Media",
            Self::ResumesProfiles => "Resumes",
            Self::PhotosEvents => "Photos",
            Self::Screenshots => "Screenshots",
            Self::SavedImages => "Saved_Images",
            Self::Videos => "Videos",
            Self::Audio => "Audio",
            Self::Archives => "Archives",
            Self::Installers => "Installers",
            Self::DesignAnd3d => "Design_and_3D",
            Self::Fonts => "Fonts",
            Self::CodeAndData => "Code_and_Data",
            Self::PersonalFolder => "Personal",
            Self::Other => "review_queue",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RouteSource {
    PersonalTrainer,
    ModernBase,
    MediaExif,
    MetadataRule,
    ReviewFallback,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RoutePlanV2 {
    pub schema_version: String,
    pub base_category: BaseCategory,
    pub fine_category: Option<String>,
    pub iso_date: Option<String>,
    pub target_folder: String,
    pub suggested_filename: String,
    pub confidence: f32,
    pub needs_review: bool,
    pub route_source: RouteSource,
}

pub const ALLOWED_DOCUMENT_EXTENSIONS: &[&str] = &[
    "pdf", "docx", "xlsx", "pptx", "txt", "md", "csv", "eml", "png", "jpg", "jpeg", "webp", "tif",
    "tiff", "bmp",
];

pub const ALLOWED_PHOTO_RAW_EXTENSIONS: &[&str] = &[
    "heic", "heif", "avif", "cr2", "cr3", "nef", "nrw", "arw", "srf", "dng", "raf", "orf", "rw2",
    "pef", "iiq",
];

pub const ALLOWED_SIDECAR_EXTENSIONS: &[&str] = &["xmp", "aae"];

pub const ALLOWED_VIDEO_EXTENSIONS: &[&str] = &[
    "mp4", "mov", "3gp", "m4v", "mts", "m2ts", "mkv", "avi", "wmv", "flv", "webm", "mpg", "mpeg",
];

pub const ALLOWED_AUDIO_EXTENSIONS: &[&str] = &[
    "mp3", "wav", "flac", "m4a", "ogg", "opus", "aac", "wma", "aiff",
];

pub const ALLOWED_ARCHIVE_EXTENSIONS: &[&str] = &[
    "zip", "rar", "7z", "tar", "gz", "bz2", "xz", "tgz", "zst",
];

pub const ALLOWED_INSTALLER_EXTENSIONS: &[&str] = &[
    "exe", "msi", "msix", "appx", "iso", "img", "dmg",
];

pub const ALLOWED_DESIGN_3D_EXTENSIONS: &[&str] = &[
    "psd", "psb", "ai", "eps", "fig", "xd", "sketch", "svg", "blend", "obj", "fbx", "stl", "gltf",
    "glb", "dwg", "dxf",
];

pub const ALLOWED_FONT_EXTENSIONS: &[&str] = &["ttf", "otf", "woff", "woff2"];

pub const ALLOWED_CODE_DATA_EXTENSIONS: &[&str] = &[
    "sql", "json", "xml", "yaml", "yml", "toml", "py", "rs", "js", "ts", "html", "htm", "css",
];

pub fn is_non_exec_sortable_extension(ext: &str) -> bool {
    ALLOWED_DOCUMENT_EXTENSIONS.contains(&ext)
        || ALLOWED_PHOTO_RAW_EXTENSIONS.contains(&ext)
        || ALLOWED_SIDECAR_EXTENSIONS.contains(&ext)
        || ALLOWED_VIDEO_EXTENSIONS.contains(&ext)
        || ALLOWED_AUDIO_EXTENSIONS.contains(&ext)
        || ALLOWED_ARCHIVE_EXTENSIONS.contains(&ext)
        || ALLOWED_DESIGN_3D_EXTENSIONS.contains(&ext)
        || ALLOWED_FONT_EXTENSIONS.contains(&ext)
        || ALLOWED_CODE_DATA_EXTENSIONS.contains(&ext)
        || matches!(ext, "iso" | "img" | "dmg")
}

pub fn is_valid_file_slot(slot: &str) -> bool {
    matches!(
        slot,
        "F0" | "F1" | "F2" | "F3" | "F4" | "F5" | "F6" | "F7" | "F8" | "F9" | "F10" | "F11"
    )
}

pub fn is_valid_folder_slot(slot: &str) -> bool {
    matches!(slot, "D0" | "D1" | "D2" | "D3" | "D4" | "D5" | "D6" | "D7")
}

pub fn is_valid_iso_date(date: &str, max_year: i32) -> bool {
    let b = date.as_bytes();
    if b.len() != 10 || b[4] != b'-' || b[7] != b'-' {
        return false;
    }
    let year: i32 = match date[0..4].parse() {
        Ok(y) => y,
        Err(_) => return false,
    };
    let month: u32 = match date[5..7].parse() {
        Ok(m) => m,
        Err(_) => return false,
    };
    let day: u32 = match date[8..10].parse() {
        Ok(d) => d,
        Err(_) => return false,
    };
    if year < 1900 || year > max_year || !(1..=12).contains(&month) {
        return false;
    }
    let max_day = match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
            if leap { 29 } else { 28 }
        }
        _ => return false,
    };
    (1..=max_day).contains(&day)
}

pub fn is_hex64(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

impl RoutePlanV2 {
    pub fn validate(&self, max_year: i32) -> Result<(), SchemaError> {
        if !(0.0..=1.0).contains(&self.confidence) {
            return Err(SchemaError::InvalidConfidence(self.confidence));
        }
        if let Some(ref dt) = self.iso_date {
            if !is_valid_iso_date(dt, max_year) {
                return Err(SchemaError::InvalidIsoDate(dt.clone()));
            }
        }
        let ext = self
            .suggested_filename
            .rsplit_once('.')
            .map(|(_, e)| e.to_ascii_lowercase())
            .unwrap_or_default();
        let allowed = if self.base_category == BaseCategory::Installers {
            ALLOWED_INSTALLER_EXTENSIONS.contains(&ext.as_str())
        } else {
            is_non_exec_sortable_extension(&ext)
        };
        if !allowed {
            return Err(SchemaError::DisallowedExtension(ext));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstainReason {
    VagueRequest,
    AmbiguousFile,
    MissingFile,
    MissingDestination,
    LowConfidence,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CannotAnswerReason {
    OutOfScope,
    UnsupportedOperation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatIntent {
    Greeting,
    Capabilities,
    Thanks,
    Goodbye,
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_valid_ext_filter(ext: &str) -> bool {
    (1..=8).contains(&ext.len())
        && ext
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

fn is_valid_tag_value(tag: &str) -> bool {
    let b = tag.as_bytes();
    (1..=40).contains(&b.len())
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && b.iter()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'_' || *c == b'-')
}

fn is_valid_sort_mode(mode: &str) -> bool {
    matches!(mode, "docs" | "photos" | "nondocs" | "all")
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "tool", content = "args", rename_all = "snake_case", deny_unknown_fields)]
pub enum ActionPlanV2 {
    SearchFiles {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        query_span: Option<[u8; 2]>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        date_from: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        date_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ext: Option<String>,
    },
    ProposeMove {
        file_slot: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder_slot: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        new_folder: Option<String>,
    },
    FindAndMove {
        query: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        date_from: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        date_to: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ext: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder_slot: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        new_folder: Option<String>,
    },
    ProposeSort {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        mode: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder_slot: Option<String>,
        #[serde(default, skip_serializing_if = "is_false")]
        group_events: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        top_level_only: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        split_raw: bool,
        #[serde(default, skip_serializing_if = "is_false")]
        by_camera: bool,
    },
    ProposeRename {
        file_slot: String,
        new_stem: String,
    },
    TagFiles {
        file_slot: String,
        tag: String,
    },
    OpenFile {
        file_slot: String,
    },
    SummarizeFile {
        file_slot: String,
    },
    ProposeUndo {
        target: String,
    },
    FlagDups {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder_slot: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        folder: Option<String>,
    },
    AskUser {
        reason: AbstainReason,
    },
    CannotAnswer {
        reason: CannotAnswerReason,
    },
    ChatReply {
        intent: ChatIntent,
    },
}

impl ActionPlanV2 {
    pub fn validate(&self, max_year: i32) -> Result<(), SchemaError> {
        match self {
            Self::SearchFiles {
                query,
                date_from,
                date_to,
                ext,
                ..
            } => {
                let q = query.trim();
                if q.is_empty() || q.len() > 120 {
                    return Err(SchemaError::InvalidArgument("invalid query length".to_string()));
                }
                let filter_max_year = max_year.max(2100);
                if let Some(d) = date_from {
                    if !is_valid_iso_date(d, filter_max_year) {
                        return Err(SchemaError::InvalidIsoDate(d.clone()));
                    }
                }
                if let Some(d) = date_to {
                    if !is_valid_iso_date(d, filter_max_year) {
                        return Err(SchemaError::InvalidIsoDate(d.clone()));
                    }
                }
                if let (Some(a), Some(b)) = (date_from, date_to) {
                    if a > b {
                        return Err(SchemaError::InvalidIsoDate(format!("{a}..{b}")));
                    }
                }
                if let Some(e) = ext {
                    if !is_valid_ext_filter(e) {
                        return Err(SchemaError::InvalidArgument(format!("invalid ext: {e}")));
                    }
                }
            }
            Self::ProposeMove {
                file_slot,
                folder_slot,
                new_folder,
            } => {
                if !is_valid_file_slot(file_slot) {
                    return Err(SchemaError::InvalidSlot(file_slot.clone()));
                }
                if let Some(d) = folder_slot {
                    if !is_valid_folder_slot(d) {
                        return Err(SchemaError::InvalidSlot(d.clone()));
                    }
                }
                let has_new = new_folder.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
                if folder_slot.is_none() && !has_new {
                    return Err(SchemaError::MissingDestination);
                }
                if folder_slot.is_some() && has_new {
                    return Err(SchemaError::InvalidArgument(
                        "folder_slot and new_folder are mutually exclusive".to_string(),
                    ));
                }
            }
            Self::FindAndMove {
                query,
                date_from,
                date_to,
                ext,
                folder_slot,
                new_folder,
            } => {
                let q = query.trim();
                if q.is_empty() || q.len() > 120 {
                    return Err(SchemaError::InvalidArgument("invalid query length".to_string()));
                }
                let filter_max_year = max_year.max(2100);
                if let Some(d) = date_from {
                    if !is_valid_iso_date(d, filter_max_year) {
                        return Err(SchemaError::InvalidIsoDate(d.clone()));
                    }
                }
                if let Some(d) = date_to {
                    if !is_valid_iso_date(d, filter_max_year) {
                        return Err(SchemaError::InvalidIsoDate(d.clone()));
                    }
                }
                if let (Some(a), Some(b)) = (date_from, date_to) {
                    if a > b {
                        return Err(SchemaError::InvalidIsoDate(format!("{a}..{b}")));
                    }
                }
                if let Some(e) = ext {
                    if !is_valid_ext_filter(e) {
                        return Err(SchemaError::InvalidArgument(format!("invalid ext: {e}")));
                    }
                }
                if let Some(d) = folder_slot {
                    if !is_valid_folder_slot(d) {
                        return Err(SchemaError::InvalidSlot(d.clone()));
                    }
                }
                let has_new = new_folder.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
                if folder_slot.is_none() && !has_new {
                    return Err(SchemaError::MissingDestination);
                }
                if folder_slot.is_some() && has_new {
                    return Err(SchemaError::InvalidArgument(
                        "folder_slot and new_folder are mutually exclusive".to_string(),
                    ));
                }
            }
            Self::ProposeSort {
                mode,
                folder_slot,
                ..
            } => {
                if let Some(m) = mode {
                    if !is_valid_sort_mode(m) {
                        return Err(SchemaError::InvalidArgument(format!("invalid sort mode: {m}")));
                    }
                }
                if let Some(d) = folder_slot {
                    if !is_valid_folder_slot(d) {
                        return Err(SchemaError::InvalidSlot(d.clone()));
                    }
                }
            }
            Self::ProposeRename {
                file_slot,
                new_stem,
            } => {
                if !is_valid_file_slot(file_slot) {
                    return Err(SchemaError::InvalidSlot(file_slot.clone()));
                }
                let s = new_stem.trim();
                if s.is_empty()
                    || s.len() > 120
                    || s.contains('/')
                    || s.contains('\\')
                    || s.contains(':')
                    || s.contains("..")
                {
                    return Err(SchemaError::InvalidArgument(format!("invalid new_stem: {new_stem}")));
                }
            }
            Self::TagFiles { file_slot, tag } => {
                if !is_valid_file_slot(file_slot) {
                    return Err(SchemaError::InvalidSlot(file_slot.clone()));
                }
                if !is_valid_tag_value(tag) {
                    return Err(SchemaError::InvalidArgument(format!("invalid tag: {tag}")));
                }
            }
            Self::OpenFile { file_slot } | Self::SummarizeFile { file_slot } => {
                if !is_valid_file_slot(file_slot) {
                    return Err(SchemaError::InvalidSlot(file_slot.clone()));
                }
            }
            Self::FlagDups { folder_slot, .. } => {
                if let Some(d) = folder_slot {
                    if !is_valid_folder_slot(d) {
                        return Err(SchemaError::InvalidSlot(d.clone()));
                    }
                }
            }
            Self::ProposeUndo { target } => {
                let t = target.trim();
                if t.is_empty() || t.len() > 120 {
                    return Err(SchemaError::InvalidArgument("invalid undo target".to_string()));
                }
            }
            Self::AskUser { .. } | Self::CannotAnswer { .. } | Self::ChatReply { .. } => {}
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum OperationKind {
    Move,
    Rename,
    Quarantine,
    Tag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ManifestKind {
    CommandMove,
    FindAndMove,
    BatchSort,
    DedupQuarantine,
    CommandRename,
    CommandTag,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ManifestStatus {
    Pending,
    Applied,
    Cancelled,
    Failed,
    Expired,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlannedOperationV2 {
    pub op: OperationKind,
    pub old_rel_path: String,
    pub new_rel_path: String,
    #[serde(default)]
    pub tag_value: Option<String>,
    pub sha256_before: String,
    pub blake3_before: String,
    pub size_bytes: u64,
    pub mtime_ns: i64,
    pub reason: String,
    pub confidence: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DryRunManifestV2 {
    pub schema_version: String,
    pub manifest_id: String,
    pub manifest_sha256: String,
    pub kind: ManifestKind,
    pub status: ManifestStatus,
    pub created_at: String,
    pub operations: Vec<PlannedOperationV2>,
}

impl DryRunManifestV2 {
    pub fn validate(&self) -> Result<(), SchemaError> {
        if !is_hex64(&self.manifest_sha256) {
            return Err(SchemaError::InvalidHash(self.manifest_sha256.clone()));
        }
        for op in &self.operations {
            if !is_hex64(&op.sha256_before) {
                return Err(SchemaError::InvalidHash(op.sha256_before.clone()));
            }
            if !is_hex64(&op.blake3_before) {
                return Err(SchemaError::InvalidHash(op.blake3_before.clone()));
            }
            if !(0.0..=1.0).contains(&op.confidence) {
                return Err(SchemaError::InvalidConfidence(op.confidence));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct DedupThresholds {
    pub near_jaccard_char5: f64,
    pub near_jaccard_word1: f64,
    pub wrapper_containment_char5: f64,
    pub partial_containment_char5: f64,
    pub partial_max_word_ratio: f64,
    pub partial_min_jaccard_char5: f64,
    pub template_guard_min_char5: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct DedupRules {
    pub version: String,
    pub thresholds: DedupThresholds,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RrfParams {
    pub k: f64,
    pub fts_weight: f64,
    pub vec_weight: f64,
    pub candidate_pool_k: usize,
    pub top_k: usize,
    pub deduplicate_by_doc: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RrfConfig {
    pub schema_version: String,
    pub zero_pretrained_weights: bool,
    pub rrf: RrfParams,
}
