use std::collections::HashMap;

use sbup_contracts::SharedBpeTokenizer;

const ALL_TOOLS: &[&str] = &[
    "search_files",
    "propose_move",
    "find_and_move",
    "propose_sort",
    "propose_rename",
    "tag_files",
    "open_file",
    "summarize_file",
    "propose_undo",
    "flag_dups",
    "ask_user",
    "cannot_answer",
    "chat_reply",
];

const SORT_MODES: &[&str] = &["docs", "photos", "nondocs", "all"];
const WHEN_PRESETS: &[&str] = &[
    "yesterday",
    "last_week",
    "this_month",
    "last_month",
    "this_year",
    "2023",
    "2024",
    "2025",
    "2026",
];
const ASK_REASONS: &[&str] = &[
    "vague_request",
    "ambiguous_file",
    "missing_file",
    "missing_destination",
    "low_confidence",
];
const CANNOT_REASONS: &[&str] = &["out_of_scope", "unsupported_operation"];
const CHAT_INTENTS: &[&str] = &["greeting", "capabilities", "thanks", "goodbye"];

fn is_file_required_tool(tool: &str) -> bool {
    matches!(
        tool,
        "propose_move" | "propose_rename" | "tag_files" | "open_file" | "summarize_file"
    )
}

#[derive(Debug, Clone)]
struct ByteTrie {
    children: Vec<HashMap<u8, usize>>,
    terminal: Vec<bool>,
}

impl ByteTrie {
    fn new(entries: &[&[u8]]) -> Self {
        let mut children = vec![HashMap::new()];
        let mut terminal = vec![false];
        for entry in entries {
            let mut node = 0usize;
            for &b in *entry {
                let nxt = if let Some(&existing) = children[node].get(&b) {
                    existing
                } else {
                    let id = children.len();
                    children[node].insert(b, id);
                    children.push(HashMap::new());
                    terminal.push(false);
                    id
                };
                node = nxt;
            }
            terminal[node] = true;
        }
        Self { children, terminal }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum EnumKind {
    Ask,
    Cannot,
    Chat,
    SortMode,
    When,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum DateCont {
    SearchFrom,
    SearchTo,
    FamFrom,
    FamTo,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum NextCont {
    Done,
    CloseObj,
    SearchOpt(u8, Option<String>),
    FamOpt(u8, Option<String>),
    DestAfterQ,
    AfterRenameSlot,
    AfterTagSlot,
    SortOpt(u8, u8),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum FsmState {
    Dead,
    Done,
    Lit(&'static [u8], u8, NextCont),
    Tool(usize, String),
    FSlot(usize, NextCont),
    DSlot(usize, NextCont),
    TrieEnum(EnumKind, usize, NextCont),
    Free {
        next: NextCont,
        non_empty: bool,
        escaped: bool,
        utf8_state: u8,
        byte_len: u8,
        max_bytes: u8,
    },
    Date {
        prefix: String,
        min_date: Option<String>,
        cont: DateCont,
    },
    Ext(u8, NextCont),
    Tag(u8, NextCont),
    Stem(u8, u8, NextCont),
    NewFolder(u8, u8, u8, NextCont),
    DestAfterQ,
    DestKeyOpen,
    DestKeyChoose,
    SearchOpt(u8, Option<String>),
    SearchKeyQ(u8, Option<String>),
    SearchKey1(u8, Option<String>),
    SearchDateWhich(u8, Option<String>),
    FamOpt(u8, Option<String>),
    FamKeyQ(u8, Option<String>),
    FamKey1(u8, Option<String>),
    FamDateWhich(u8, Option<String>),
    FlagOpt,
    SortOpt(u8, u8),
    SortKeyQ(u8),
    SortKey(u8),
}

impl FsmState {
    pub fn is_tool_state(&self) -> bool {
        matches!(self, Self::Tool(_, _))
    }
}

fn days_in_month(year: i32, month: u32) -> u32 {
    match month {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            let leap = (year % 4 == 0 && year % 100 != 0) || (year % 400 == 0);
            if leap { 29 } else { 28 }
        }
        _ => 0,
    }
}

fn is_valid_date_prefix(prefix: &str, max_year: i32, min_date: Option<&str>) -> bool {
    let b = prefix.as_bytes();
    let n = b.len();
    if n == 0 {
        return true;
    }
    if n >= 1 && b[0] != b'1' && b[0] != b'2' {
        return false;
    }
    if n >= 2 && &prefix[0..2] != "19" && &prefix[0..2] != "20" {
        return false;
    }
    if n >= 3 && !b[2].is_ascii_digit() {
        return false;
    }
    if n >= 4 {
        if !b[3].is_ascii_digit() {
            return false;
        }
        let yr: i32 = match prefix[0..4].parse() {
            Ok(v) => v,
            Err(_) => return false,
        };
        if yr < 1900 || yr > max_year {
            return false;
        }
    }
    if n >= 5 && b[4] != b'-' {
        return false;
    }
    if n >= 6 && b[5] != b'0' && b[5] != b'1' {
        return false;
    }
    if n >= 7 {
        if !b[6].is_ascii_digit() {
            return false;
        }
        let mo: u32 = match prefix[5..7].parse() {
            Ok(v) => v,
            Err(_) => return false,
        };
        if !(1..=12).contains(&mo) {
            return false;
        }
    }
    if n >= 8 && b[7] != b'-' {
        return false;
    }
    if n >= 9 && !matches!(b[8], b'0'..=b'3') {
        return false;
    }
    if n == 10 {
        if !b[9].is_ascii_digit() {
            return false;
        }
        let yr: i32 = prefix[0..4].parse().unwrap_or(0);
        let mo: u32 = prefix[5..7].parse().unwrap_or(0);
        let dy: u32 = prefix[8..10].parse().unwrap_or(0);
        if dy < 1 || dy > days_in_month(yr, mo) {
            return false;
        }
    }
    if let Some(min_s) = min_date {
        if n <= min_s.len() && prefix < &min_s[..n] {
            return false;
        }
    }
    true
}

fn is_alnum(b: u8) -> bool {
    b.is_ascii_alphanumeric()
}

fn is_lower_alnum(b: u8) -> bool {
    b.is_ascii_lowercase() || b.is_ascii_digit()
}

fn is_tag_byte(b: u8) -> bool {
    is_lower_alnum(b) || b == b'_' || b == b'-'
}

fn is_stem_byte(b: u8) -> bool {
    is_alnum(b) || matches!(b, b' ' | b'_' | b'-' | b'.')
}

fn cont_to_state(cont: NextCont) -> FsmState {
    match cont {
        NextCont::Done => FsmState::Done,
        NextCont::CloseObj => FsmState::Lit(b"}}\n", 0, NextCont::Done),
        NextCont::SearchOpt(stage, min_d) => FsmState::SearchOpt(stage, min_d),
        NextCont::FamOpt(stage, min_d) => FsmState::FamOpt(stage, min_d),
        NextCont::DestAfterQ => FsmState::DestAfterQ,
        NextCont::AfterRenameSlot => FsmState::Lit(b",\"new_stem\":\"", 0, NextCont::AfterRenameSlot),
        NextCont::AfterTagSlot => FsmState::Lit(b",\"tag\":\"", 0, NextCont::AfterTagSlot),
        NextCont::SortOpt(stage, has_prev) => FsmState::SortOpt(stage, has_prev),
    }
}

pub struct BrainActionFsmV2 {
    eos_id: u16,
    token_bytes: Vec<Vec<u8>>,
    max_year: i32,
    has_folders: bool,
    tool_trie: ByteTrie,
    file_trie: Option<ByteTrie>,
    folder_trie: Option<ByteTrie>,
    sort_mode_trie: ByteTrie,
    when_trie: ByteTrie,
    ask_trie: ByteTrie,
    cannot_trie: ByteTrie,
    chat_trie: ByteTrie,
    cache: HashMap<FsmState, Vec<u16>>,
}

impl BrainActionFsmV2 {
    pub fn new(
        tokenizer: &SharedBpeTokenizer,
        file_slots: &[String],
        folder_slots: &[String],
        max_year: i32,
    ) -> Self {
        let mut token_bytes = Vec::with_capacity(tokenizer.num_regular_tokens());
        for tid in 0..tokenizer.num_regular_tokens() {
            token_bytes.push(
                tokenizer
                    .token_bytes(tid as u16)
                    .unwrap_or(&[])
                    .to_vec(),
            );
        }

        let has_files = !file_slots.is_empty();
        let has_folders = !folder_slots.is_empty();
        let allowed_tools: Vec<&[u8]> = ALL_TOOLS
            .iter()
            .filter(|t| has_files || !is_file_required_tool(t))
            .map(|t| t.as_bytes())
            .collect();
        let f_entries: Vec<&[u8]> = file_slots.iter().map(|s| s.as_bytes()).collect();
        let d_entries: Vec<&[u8]> = folder_slots.iter().map(|s| s.as_bytes()).collect();
        let sm_entries: Vec<&[u8]> = SORT_MODES.iter().map(|s| s.as_bytes()).collect();
        let when_entries: Vec<&[u8]> = WHEN_PRESETS.iter().map(|s| s.as_bytes()).collect();
        let ask_entries: Vec<&[u8]> = ASK_REASONS.iter().map(|s| s.as_bytes()).collect();
        let can_entries: Vec<&[u8]> = CANNOT_REASONS.iter().map(|s| s.as_bytes()).collect();
        let chat_entries: Vec<&[u8]> = CHAT_INTENTS.iter().map(|s| s.as_bytes()).collect();

        Self {
            eos_id: tokenizer.special().eos,
            token_bytes,
            max_year,
            has_folders,
            tool_trie: ByteTrie::new(&allowed_tools),
            file_trie: has_files.then(|| ByteTrie::new(&f_entries)),
            folder_trie: has_folders.then(|| ByteTrie::new(&d_entries)),
            sort_mode_trie: ByteTrie::new(&sm_entries),
            when_trie: ByteTrie::new(&when_entries),
            ask_trie: ByteTrie::new(&ask_entries),
            cannot_trie: ByteTrie::new(&can_entries),
            chat_trie: ByteTrie::new(&chat_entries),
            cache: HashMap::with_capacity(256),
        }
    }

    pub(crate) fn initial_state(&self) -> FsmState {
        FsmState::Lit(b"{\"tool\":\"", 0, NextCont::Done)
    }

    fn finish_lit(&self, lit: &'static [u8], next: NextCont) -> FsmState {
        if lit == b"{\"tool\":\"" {
            return FsmState::Tool(0, String::new());
        }
        if lit == b",\"args\":{\"query\":\"" {
            return match next {
                NextCont::SearchOpt(s, d) => FsmState::Free {
                    next: NextCont::SearchOpt(s, d),
                    non_empty: false,
                    escaped: false,
                    utf8_state: 0,
                    byte_len: 0,
                    max_bytes: 120,
                },
                NextCont::FamOpt(s, d) => FsmState::Free {
                    next: NextCont::FamOpt(s, d),
                    non_empty: false,
                    escaped: false,
                    utf8_state: 0,
                    byte_len: 0,
                    max_bytes: 120,
                },
                _ => FsmState::Dead,
            };
        }
        if lit == b",\"args\":{\"file_slot\":\"" {
            return FsmState::FSlot(0, next);
        }
        if lit == b",\"args\":{\"target\":\"" {
            return FsmState::Free {
                next: NextCont::CloseObj,
                non_empty: false,
                escaped: false,
                utf8_state: 0,
                byte_len: 0,
                max_bytes: 120,
            };
        }
        if lit == b",\"args\":{\"reason\":\"" {
            return match next {
                NextCont::Done => FsmState::TrieEnum(EnumKind::Ask, 0, NextCont::CloseObj),
                NextCont::CloseObj => FsmState::TrieEnum(EnumKind::Cannot, 0, NextCont::CloseObj),
                _ => FsmState::Dead,
            };
        }
        if lit == b",\"args\":{\"intent\":\"" {
            return FsmState::TrieEnum(EnumKind::Chat, 0, NextCont::CloseObj);
        }
        if lit == b",\"args\":{" {
            return match next {
                NextCont::SortOpt(s, p) => FsmState::SortOpt(s, p),
                NextCont::Done => FsmState::FlagOpt,
                _ => FsmState::Dead,
            };
        }
        if lit == b",\"new_stem\":\"" {
            return FsmState::Stem(0, 0, NextCont::CloseObj);
        }
        if lit == b",\"tag\":\"" {
            return FsmState::Tag(0, NextCont::CloseObj);
        }
        if lit == b"older_slot\":\"" || lit == b"folder_slot\":\"" {
            return FsmState::DSlot(0, next);
        }
        if lit == b"ew_folder\":\"" {
            return FsmState::NewFolder(0, 0, 0, NextCont::CloseObj);
        }
        if lit == b"ate_" {
            return match next {
                NextCont::SearchOpt(s, d) => FsmState::SearchDateWhich(s, d),
                NextCont::FamOpt(s, d) => FsmState::FamDateWhich(s, d),
                _ => FsmState::Dead,
            };
        }
        if lit == b"rom\":\"" {
            return match next {
                NextCont::SearchOpt(_, _) => FsmState::Date {
                    prefix: String::new(),
                    min_date: None,
                    cont: DateCont::SearchFrom,
                },
                NextCont::FamOpt(_, _) => FsmState::Date {
                    prefix: String::new(),
                    min_date: None,
                    cont: DateCont::FamFrom,
                },
                _ => FsmState::Dead,
            };
        }
        if lit == b"o\":\"" {
            return match next {
                NextCont::SearchOpt(_, d) => FsmState::Date {
                    prefix: String::new(),
                    min_date: d,
                    cont: DateCont::SearchTo,
                },
                NextCont::FamOpt(_, d) => FsmState::Date {
                    prefix: String::new(),
                    min_date: d,
                    cont: DateCont::FamTo,
                },
                _ => FsmState::Dead,
            };
        }
        if lit == b"xt\":\"" {
            return FsmState::Ext(0, next);
        }
        if lit == b"hen\":\"" {
            return FsmState::TrieEnum(EnumKind::When, 0, next);
        }
        if lit == b"ode\":\"" {
            return FsmState::TrieEnum(EnumKind::SortMode, 0, next);
        }
        cont_to_state(next)
    }

    fn after_tool_name(&self, tool: &str) -> FsmState {
        match tool {
            "search_files" => FsmState::Lit(b",\"args\":{\"query\":\"", 0, NextCont::SearchOpt(0, None)),
            "propose_move" => FsmState::Lit(b",\"args\":{\"file_slot\":\"", 0, NextCont::DestAfterQ),
            "find_and_move" => FsmState::Lit(b",\"args\":{\"query\":\"", 0, NextCont::FamOpt(0, None)),
            "propose_sort" => FsmState::Lit(b",\"args\":{", 0, NextCont::SortOpt(0, 0)),
            "propose_rename" => {
                FsmState::Lit(b",\"args\":{\"file_slot\":\"", 0, NextCont::AfterRenameSlot)
            }
            "tag_files" => FsmState::Lit(b",\"args\":{\"file_slot\":\"", 0, NextCont::AfterTagSlot),
            "open_file" | "summarize_file" => {
                FsmState::Lit(b",\"args\":{\"file_slot\":\"", 0, NextCont::CloseObj)
            }
            "propose_undo" => FsmState::Lit(b",\"args\":{\"target\":\"", 0, NextCont::CloseObj),
            "flag_dups" => FsmState::Lit(b",\"args\":{", 0, NextCont::Done),
            "ask_user" => FsmState::Lit(b",\"args\":{\"reason\":\"", 0, NextCont::Done),
            "cannot_answer" => FsmState::Lit(b",\"args\":{\"reason\":\"", 0, NextCont::CloseObj),
            "chat_reply" => FsmState::Lit(b",\"args\":{\"intent\":\"", 0, NextCont::CloseObj),
            _ => FsmState::Dead,
        }
    }

    fn step_byte(&self, state: &FsmState, b: u8) -> FsmState {
        match state {
            FsmState::Dead | FsmState::Done => FsmState::Dead,
            FsmState::Lit(lit, pos, next) => {
                let p = *pos as usize;
                if p < lit.len() && b == lit[p] {
                    if p + 1 == lit.len() {
                        self.finish_lit(lit, next.clone())
                    } else {
                        FsmState::Lit(lit, pos + 1, next.clone())
                    }
                } else {
                    FsmState::Dead
                }
            }
            FsmState::Tool(node, prefix) => {
                if b == b'"' {
                    if self.tool_trie.terminal[*node] {
                        self.after_tool_name(prefix)
                    } else {
                        FsmState::Dead
                    }
                } else if let Some(&nxt) = self.tool_trie.children[*node].get(&b) {
                    let mut p = prefix.clone();
                    p.push(b as char);
                    FsmState::Tool(nxt, p)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::FSlot(node, next) => {
                let Some(ref trie) = self.file_trie else {
                    return FsmState::Dead;
                };
                if b == b'"' {
                    if trie.terminal[*node] {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if let Some(&nxt) = trie.children[*node].get(&b) {
                    FsmState::FSlot(nxt, next.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::DSlot(node, next) => {
                let Some(ref trie) = self.folder_trie else {
                    return FsmState::Dead;
                };
                if b == b'"' {
                    if trie.terminal[*node] {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if let Some(&nxt) = trie.children[*node].get(&b) {
                    FsmState::DSlot(nxt, next.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::TrieEnum(kind, node, next) => {
                let trie = match kind {
                    EnumKind::Ask => &self.ask_trie,
                    EnumKind::Cannot => &self.cannot_trie,
                    EnumKind::Chat => &self.chat_trie,
                    EnumKind::SortMode => &self.sort_mode_trie,
                    EnumKind::When => &self.when_trie,
                };
                if b == b'"' {
                    if trie.terminal[*node] {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if let Some(&nxt) = trie.children[*node].get(&b) {
                    FsmState::TrieEnum(*kind, nxt, next.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::Free {
                next,
                non_empty,
                escaped,
                utf8_state,
                byte_len,
                max_bytes,
            } => {
                if *utf8_state != 0 {
                    if *byte_len >= *max_bytes {
                        return FsmState::Dead;
                    }
                    let next_u8 = match (*utf8_state, b) {
                        (1, 0x80..=0xBF) => 0,
                        (2, 0x80..=0xBF) => 1,
                        (3, 0xA0..=0xBF) => 1,
                        (4, 0x80..=0x9F) => 1,
                        (5, 0x90..=0xBF) => 2,
                        (6, 0x80..=0x8F) => 2,
                        (7, 0x80..=0xBF) => 2,
                        _ => return FsmState::Dead,
                    };
                    return FsmState::Free {
                        next: next.clone(),
                        non_empty: true,
                        escaped: false,
                        utf8_state: next_u8,
                        byte_len: byte_len + 1,
                        max_bytes: *max_bytes,
                    };
                }
                if *escaped {
                    if matches!(b, b'"' | b'\\' | b'/') && *byte_len < *max_bytes {
                        return FsmState::Free {
                            next: next.clone(),
                            non_empty: true,
                            escaped: false,
                            utf8_state: 0,
                            byte_len: byte_len + 1,
                            max_bytes: *max_bytes,
                        };
                    }
                    return FsmState::Dead;
                }
                if b == b'"' {
                    return if *non_empty {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    };
                }
                if *byte_len >= *max_bytes {
                    return FsmState::Dead;
                }
                if b == b'\\' {
                    return FsmState::Free {
                        next: next.clone(),
                        non_empty: *non_empty,
                        escaped: true,
                        utf8_state: 0,
                        byte_len: byte_len + 1,
                        max_bytes: *max_bytes,
                    };
                }
                if b < 0x20 || b == 0x7F {
                    return FsmState::Dead;
                }
                if b < 0x80 {
                    return FsmState::Free {
                        next: next.clone(),
                        non_empty: *non_empty || b != b' ',
                        escaped: false,
                        utf8_state: 0,
                        byte_len: byte_len + 1,
                        max_bytes: *max_bytes,
                    };
                }
                let next_u8 = match b {
                    0xC2..=0xDF => 1,
                    0xE0 => 3,
                    0xE1..=0xEC | 0xEE..=0xEF => 2,
                    0xED => 4,
                    0xF0 => 5,
                    0xF1..=0xF3 => 7,
                    0xF4 => 6,
                    _ => return FsmState::Dead,
                };
                FsmState::Free {
                    next: next.clone(),
                    non_empty: *non_empty,
                    escaped: false,
                    utf8_state: next_u8,
                    byte_len: byte_len + 1,
                    max_bytes: *max_bytes,
                }
            }
            FsmState::Date {
                prefix,
                min_date,
                cont,
            } => {
                if prefix.len() < 10 {
                    if !(0x20..=0x7E).contains(&b) {
                        return FsmState::Dead;
                    }
                    let mut cand = prefix.clone();
                    cand.push(b as char);
                    if is_valid_date_prefix(&cand, self.max_year, min_date.as_deref()) {
                        FsmState::Date {
                            prefix: cand,
                            min_date: min_date.clone(),
                            cont: *cont,
                        }
                    } else {
                        FsmState::Dead
                    }
                } else if b == b'"' {
                    match cont {
                        DateCont::SearchFrom => FsmState::SearchOpt(1, Some(prefix.clone())),
                        DateCont::SearchTo => FsmState::SearchOpt(2, Some(prefix.clone())),
                        DateCont::FamFrom => FsmState::FamOpt(1, Some(prefix.clone())),
                        DateCont::FamTo => FsmState::FamOpt(2, Some(prefix.clone())),
                    }
                } else {
                    FsmState::Dead
                }
            }
            FsmState::Ext(len, next) => {
                if b == b'"' {
                    if *len >= 1 {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *len < 8 && is_lower_alnum(b) {
                    FsmState::Ext(len + 1, next.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::Tag(len, next) => {
                if b == b'"' {
                    if *len >= 1 {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *len == 0 {
                    if is_lower_alnum(b) {
                        FsmState::Tag(1, next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *len < 40 && is_tag_byte(b) {
                    FsmState::Tag(len + 1, next.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::Stem(len, prev, next) => {
                if b == b'"' {
                    if *len >= 1 && *prev != b'.' && *prev != b' ' {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *len == 0 {
                    if is_alnum(b) {
                        FsmState::Stem(1, b, next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *len < 64 && is_stem_byte(b) {
                    if b == b'.' && *prev == b'.' {
                        FsmState::Dead
                    } else {
                        FsmState::Stem(len + 1, b, next.clone())
                    }
                } else {
                    FsmState::Dead
                }
            }
            FsmState::NewFolder(seg_len, slashes, prev, next) => {
                if b == b'"' {
                    if *seg_len >= 1 && *prev != b'.' && *prev != b' ' {
                        cont_to_state(next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if b == b'/' {
                    if *seg_len >= 1 && *slashes < 4 && *prev != b'.' && *prev != b' ' {
                        FsmState::NewFolder(0, slashes + 1, b, next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *seg_len == 0 {
                    if is_alnum(b) {
                        FsmState::NewFolder(1, *slashes, b, next.clone())
                    } else {
                        FsmState::Dead
                    }
                } else if *seg_len < 64 && is_stem_byte(b) {
                    if b == b'.' && *prev == b'.' {
                        FsmState::Dead
                    } else {
                        FsmState::NewFolder(seg_len + 1, *slashes, b, next.clone())
                    }
                } else {
                    FsmState::Dead
                }
            }
            FsmState::DestAfterQ => {
                if b == b',' {
                    FsmState::DestKeyOpen
                } else {
                    FsmState::Dead
                }
            }
            FsmState::DestKeyOpen => {
                if b == b'"' {
                    FsmState::DestKeyChoose
                } else {
                    FsmState::Dead
                }
            }
            FsmState::DestKeyChoose => {
                if b == b'f' && self.has_folders {
                    FsmState::Lit(b"older_slot\":\"", 0, NextCont::CloseObj)
                } else if b == b'n' {
                    FsmState::Lit(b"ew_folder\":\"", 0, NextCont::CloseObj)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SearchOpt(stage, min_d) => {
                if b == b'}' {
                    FsmState::Lit(b"}\n", 0, NextCont::Done)
                } else if b == b',' && *stage < 2 {
                    FsmState::SearchKeyQ(*stage, min_d.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SearchKeyQ(stage, min_d) => {
                if b == b'"' {
                    FsmState::SearchKey1(*stage, min_d.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SearchKey1(stage, _) => {
                if b == b'w' && *stage == 0 {
                    FsmState::Lit(b"hen\":\"", 0, NextCont::SearchOpt(1, None))
                } else if b == b'e' && *stage < 2 {
                    FsmState::Lit(b"xt\":\"", 0, NextCont::SearchOpt(2, None))
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SearchDateWhich(_, _) => FsmState::Dead,
            FsmState::FamOpt(stage, min_d) => {
                if b == b',' {
                    FsmState::FamKeyQ(*stage, min_d.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::FamKeyQ(stage, min_d) => {
                if b == b'"' {
                    FsmState::FamKey1(*stage, min_d.clone())
                } else {
                    FsmState::Dead
                }
            }
            FsmState::FamKey1(stage, _) => {
                if b == b'w' && *stage == 0 {
                    FsmState::Lit(b"hen\":\"", 0, NextCont::FamOpt(1, None))
                } else if b == b'e' && *stage < 2 {
                    FsmState::Lit(b"xt\":\"", 0, NextCont::FamOpt(2, None))
                } else if b == b'f' && self.has_folders {
                    FsmState::Lit(b"older_slot\":\"", 0, NextCont::CloseObj)
                } else if b == b'n' {
                    FsmState::Lit(b"ew_folder\":\"", 0, NextCont::CloseObj)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::FamDateWhich(_, _) => FsmState::Dead,
            FsmState::FlagOpt => {
                if b == b'}' {
                    FsmState::Lit(b"}\n", 0, NextCont::Done)
                } else if b == b'"' && self.has_folders {
                    FsmState::Lit(b"folder_slot\":\"", 0, NextCont::CloseObj)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SortOpt(stage, has_prev) => {
                if b == b'}' {
                    FsmState::Lit(b"}\n", 0, NextCont::Done)
                } else if *has_prev == 0 && b == b'"' && *stage < 6 {
                    FsmState::SortKey(*stage)
                } else if *has_prev == 1 && b == b',' && *stage < 6 {
                    FsmState::SortKeyQ(*stage)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SortKeyQ(stage) => {
                if b == b'"' {
                    FsmState::SortKey(*stage)
                } else {
                    FsmState::Dead
                }
            }
            FsmState::SortKey(stage) => {
                if b == b'm' && *stage == 0 {
                    FsmState::Lit(b"ode\":\"", 0, NextCont::SortOpt(1, 1))
                } else if b == b'f' && *stage <= 1 && self.has_folders {
                    FsmState::Lit(b"older_slot\":\"", 0, NextCont::SortOpt(2, 1))
                } else if b == b'g' && *stage <= 2 {
                    FsmState::Lit(b"roup_events\":true", 0, NextCont::SortOpt(3, 1))
                } else if b == b't' && *stage <= 3 {
                    FsmState::Lit(b"op_level_only\":true", 0, NextCont::SortOpt(4, 1))
                } else if b == b's' && *stage <= 4 {
                    FsmState::Lit(b"plit_raw\":true", 0, NextCont::SortOpt(5, 1))
                } else if b == b'b' && *stage <= 5 {
                    FsmState::Lit(b"y_camera\":true", 0, NextCont::SortOpt(6, 1))
                } else {
                    FsmState::Dead
                }
            }
        }
    }

    pub(crate) fn step_token(&self, state: &FsmState, tid: u16) -> FsmState {
        if *state == FsmState::Done {
            return if tid == self.eos_id {
                FsmState::Done
            } else {
                FsmState::Dead
            };
        }
        let idx = usize::from(tid);
        if idx >= self.token_bytes.len() {
            return FsmState::Dead;
        }
        let raw = &self.token_bytes[idx];
        if raw.is_empty() {
            return FsmState::Dead;
        }
        if let FsmState::Lit(lit, pos, _) = state {
            if raw[0] != lit[usize::from(*pos)] {
                return FsmState::Dead;
            }
        }
        let mut cur = self.step_byte(state, raw[0]);
        if cur == FsmState::Dead {
            return FsmState::Dead;
        }
        for &b in &raw[1..] {
            cur = self.step_byte(&cur, b);
            if cur == FsmState::Dead {
                return FsmState::Dead;
            }
        }
        cur
    }

    pub(crate) fn allowed_tokens(&mut self, state: &FsmState) -> &[u16] {
        let key = match state {
            FsmState::Free {
                next,
                non_empty,
                escaped: false,
                utf8_state: 0,
                byte_len,
                max_bytes,
            } if byte_len.saturating_add(16) <= *max_bytes => FsmState::Free {
                next: next.clone(),
                non_empty: *non_empty,
                escaped: false,
                utf8_state: 0,
                byte_len: 0,
                max_bytes: *max_bytes,
            },
            _ => state.clone(),
        };
        if !self.cache.contains_key(&key) {
            let mut allowed = Vec::new();
            if key == FsmState::Done {
                allowed.push(self.eos_id);
            } else {
                for tid in 0..self.token_bytes.len() {
                    let t = tid as u16;
                    if self.step_token(&key, t) != FsmState::Dead {
                        allowed.push(t);
                    }
                }
            }
            self.cache.insert(key.clone(), allowed);
        }
        self.cache.get(&key).expect("fsm cache inserted").as_slice()
    }
}
