pub mod bpe;
pub mod sanitizer;
pub mod schemas;

pub use bpe::{BpeError, SharedBpeTokenizer, SpecialTokens};
pub use sanitizer::{SanitizeReport, SanitizerError, SanitizerRules, StageDelta, sanitize_text};
pub use schemas::{
    ALLOWED_DOCUMENT_EXTENSIONS, AbstainReason, ActionPlanV2, BaseCategory, CannotAnswerReason,
    DedupRules, DryRunManifestV2, ManifestKind, ManifestStatus, OperationKind, PlannedOperationV2,
    RoutePlanV2, RouteSource, RrfConfig, SchemaError, is_hex64, is_valid_file_slot,
    is_valid_folder_slot, is_valid_iso_date,
};

pub const EMBEDDED_SCHEMA_SQL: &str = include_str!("../../../contracts/undo_journal_schema.v2.sql");
pub const EMBEDDED_DEDUP_RULES_JSON: &str = include_str!("../../../contracts/dedup_rules.json");
pub const EMBEDDED_RRF_CONFIG_JSON: &str = include_str!("../../../contracts/rrf_config.json");
pub const EMBEDDED_SANITIZER_RULES_JSON: &str =
    include_str!("../../../contracts/text_sanitizer_rules.json");
pub const EMBEDDED_REDTEAM_CASES_JSONL: &str =
    include_str!("../../../contracts/redteam_cases.jsonl");
