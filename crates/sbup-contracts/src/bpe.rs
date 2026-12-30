use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;
use thiserror::Error;
use unicode_general_category::{GeneralCategory, get_general_category};

#[derive(Debug, Error)]
pub enum BpeError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("invalid hex token bytes for token {0}: {1}")]
    InvalidHex(u16, String),
    #[error("invalid merge line {0}: {1}")]
    InvalidMergeLine(usize, String),
    #[error("unknown token id: {0}")]
    UnknownToken(u16),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpecialTokens {
    pub pad: u16,
    pub bos: u16,
    pub eos: u16,
    pub sep: u16,
    pub doc: u16,
    pub query: u16,
    pub json: u16,
    pub unk: u16,
}

#[derive(Debug, Deserialize)]
struct VocabFile {
    vocab_size: usize,
    special_tokens: Option<HashMap<String, u16>>,
    tokens: Vec<VocabEntry>,
}

#[derive(Debug, Deserialize)]
struct VocabEntry {
    id: u16,
    hex: Option<String>,
    text: Option<String>,
}

pub struct SharedBpeTokenizer {
    vocab_size: usize,
    num_regular_tokens: usize,
    special: SpecialTokens,
    id_to_bytes: Vec<Vec<u8>>,
    merge_ranks: HashMap<(u16, u16), (u32, u16)>,
}

fn is_unicode_letter(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::UppercaseLetter
            | GeneralCategory::LowercaseLetter
            | GeneralCategory::TitlecaseLetter
            | GeneralCategory::ModifierLetter
            | GeneralCategory::OtherLetter
    )
}

fn is_unicode_number(c: char) -> bool {
    matches!(
        get_general_category(c),
        GeneralCategory::DecimalNumber
            | GeneralCategory::LetterNumber
            | GeneralCategory::OtherNumber
    )
}

fn is_newline(c: char) -> bool {
    c == '\r' || c == '\n'
}

fn is_regex_whitespace(c: char) -> bool {
    c.is_whitespace()
}

fn match_contraction(rem: &str) -> Option<usize> {
    let bytes = rem.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'\'' {
        return None;
    }
    let b1 = bytes[1].to_ascii_lowercase();
    if matches!(b1, b's' | b'd' | b'm' | b't') {
        return Some(2);
    }
    if bytes.len() >= 3 {
        let b2 = bytes[2].to_ascii_lowercase();
        if (b1 == b'l' && b2 == b'l') || (b1 == b'v' && b2 == b'e') || (b1 == b'r' && b2 == b'e') {
            return Some(3);
        }
    }
    None
}

pub fn pretokenize_gpt4(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let total = text.len();

    while pos < total {
        let rem = &text[pos..];

        if let Some(len) = match_contraction(rem) {
            chunks.push(&text[pos..pos + len]);
            pos += len;
            continue;
        }

        let mut iter = rem.char_indices();
        let (_, c0) = match iter.next() {
            Some(pair) => pair,
            None => break,
        };
        let c0_len = c0.len_utf8();

        if is_unicode_letter(c0) {
            let mut end = c0_len;
            for (idx, ch) in iter {
                if is_unicode_letter(ch) {
                    end = idx + ch.len_utf8();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        if !is_newline(c0) && !is_unicode_number(c0) {
            let mut look = rem[c0_len..].char_indices();
            if let Some((_, c1)) = look.next() {
                if is_unicode_letter(c1) {
                    let mut end = c0_len + c1.len_utf8();
                    for (idx, ch) in look {
                        if is_unicode_letter(ch) {
                            end = c0_len + idx + ch.len_utf8();
                        } else {
                            break;
                        }
                    }
                    chunks.push(&text[pos..pos + end]);
                    pos += end;
                    continue;
                }
            }
        }

        if is_unicode_number(c0) {
            let mut end = c0_len;
            let mut count = 1usize;
            for (idx, ch) in rem[c0_len..].char_indices() {
                if count < 3 && is_unicode_number(ch) {
                    end = c0_len + idx + ch.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        let punct_start = if c0 == ' ' {
            let next_ch = rem[c0_len..].chars().next();
            match next_ch {
                Some(ch) if !is_regex_whitespace(ch) && !is_unicode_letter(ch) && !is_unicode_number(ch) => {
                    Some(c0_len)
                }
                _ => None,
            }
        } else if !is_regex_whitespace(c0) {
            Some(0)
        } else {
            None
        };

        if let Some(p_start) = punct_start {
            let mut end = p_start;
            let mut after_punct = rem[p_start..].char_indices().peekable();
            while let Some(&(idx, ch)) = after_punct.peek() {
                if !is_regex_whitespace(ch) && !is_unicode_letter(ch) && !is_unicode_number(ch) {
                    end = p_start + idx + ch.len_utf8();
                    after_punct.next();
                } else {
                    break;
                }
            }
            while let Some(&(idx, ch)) = after_punct.peek() {
                if is_newline(ch) {
                    end = p_start + idx + ch.len_utf8();
                    after_punct.next();
                } else {
                    break;
                }
            }
            chunks.push(&text[pos..pos + end]);
            pos += end;
            continue;
        }

        let mut ws_end = 0usize;
        let mut last_nl_end: Option<usize> = None;
        let mut ws_char_ends: Vec<usize> = Vec::new();
        for (idx, ch) in rem.char_indices() {
            if is_regex_whitespace(ch) {
                let next_end = idx + ch.len_utf8();
                ws_end = next_end;
                ws_char_ends.push(next_end);
                if is_newline(ch) {
                    last_nl_end = Some(next_end);
                }
            } else {
                break;
            }
        }

        if let Some(nl_end) = last_nl_end {
            chunks.push(&text[pos..pos + nl_end]);
            pos += nl_end;
            continue;
        }

        if pos + ws_end == total {
            chunks.push(&text[pos..pos + ws_end]);
            pos += ws_end;
            continue;
        }

        if ws_char_ends.len() >= 2 {
            let keep_end = ws_char_ends[ws_char_ends.len() - 2];
            chunks.push(&text[pos..pos + keep_end]);
            pos += keep_end;
            continue;
        }

        chunks.push(&text[pos..pos + ws_end]);
        pos += ws_end;
    }

    chunks
}

fn decode_hex(tid: u16, hex: &str) -> Result<Vec<u8>, BpeError> {
    if hex.len() % 2 != 0 {
        return Err(BpeError::InvalidHex(tid, hex.to_string()));
    }
    let mut out = Vec::with_capacity(hex.len() / 2);
    let bytes = hex.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let pair = std::str::from_utf8(&bytes[i..i + 2])
            .map_err(|_| BpeError::InvalidHex(tid, hex.to_string()))?;
        let val = u8::from_str_radix(pair, 16)
            .map_err(|_| BpeError::InvalidHex(tid, hex.to_string()))?;
        out.push(val);
        i += 2;
    }
    Ok(out)
}

fn merge_sequence(ids: &[u16], left: u16, right: u16, new_id: u16) -> Vec<u16> {
    let mut out = Vec::with_capacity(ids.len());
    let mut i = 0;
    let n = ids.len();
    while i < n {
        if i + 1 < n && ids[i] == left && ids[i + 1] == right {
            out.push(new_id);
            i += 2;
        } else {
            out.push(ids[i]);
            i += 1;
        }
    }
    out
}

impl SharedBpeTokenizer {
    pub fn from_files(
        vocab_path: impl AsRef<Path>,
        merges_path: impl AsRef<Path>,
    ) -> Result<Self, BpeError> {
        let vocab_raw = fs::read_to_string(vocab_path)?;
        let merges_raw = fs::read_to_string(merges_path)?;
        Self::from_str_contracts(&vocab_raw, &merges_raw)
    }

    pub fn from_str_contracts(vocab_json: &str, merges_txt: &str) -> Result<Self, BpeError> {
        let parsed: VocabFile = serde_json::from_str(vocab_json.trim_start_matches('\u{feff}'))?;
        let vocab_size = parsed.vocab_size;

        let special_map = parsed.special_tokens.unwrap_or_default();
        let special = SpecialTokens {
            pad: *special_map.get("<|pad|>").unwrap_or(&4088),
            bos: *special_map.get("<|bos|>").unwrap_or(&4089),
            eos: *special_map.get("<|eos|>").unwrap_or(&4090),
            sep: *special_map.get("<|sep|>").unwrap_or(&4091),
            doc: *special_map.get("<|doc|>").unwrap_or(&4092),
            query: *special_map.get("<|query|>").unwrap_or(&4093),
            json: *special_map.get("<|json|>").unwrap_or(&4094),
            unk: *special_map.get("<|unk|>").unwrap_or(&4095),
        };
        let num_regular_tokens = special_map
            .values()
            .copied()
            .min()
            .map(usize::from)
            .unwrap_or(vocab_size);

        let mut id_to_bytes = vec![Vec::new(); vocab_size];
        for b in 0..256usize {
            if b < vocab_size {
                id_to_bytes[b] = vec![b as u8];
            }
        }
        for entry in parsed.tokens {
            let idx = usize::from(entry.id);
            if idx >= vocab_size {
                continue;
            }
            if let Some(hex) = entry.hex.filter(|s| !s.is_empty()) {
                id_to_bytes[idx] = decode_hex(entry.id, &hex)?;
            } else if let Some(text) = entry.text {
                id_to_bytes[idx] = text.into_bytes();
            }
        }

        let mut merge_ranks = HashMap::new();
        let mut rank = 0u32;
        for (line_no, raw_line) in merges_txt.lines().enumerate() {
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let parts: Vec<&str> = line.split_whitespace().collect();
            if parts.len() < 3 {
                return Err(BpeError::InvalidMergeLine(line_no + 1, line.to_string()));
            }
            let left: u16 = parts[0]
                .parse()
                .map_err(|_| BpeError::InvalidMergeLine(line_no + 1, line.to_string()))?;
            let right: u16 = parts[1]
                .parse()
                .map_err(|_| BpeError::InvalidMergeLine(line_no + 1, line.to_string()))?;
            let new_id: u16 = parts[2]
                .parse()
                .map_err(|_| BpeError::InvalidMergeLine(line_no + 1, line.to_string()))?;
            merge_ranks.insert((left, right), (rank, new_id));
            let new_idx = usize::from(new_id);
            if new_idx < vocab_size && id_to_bytes[new_idx].is_empty() {
                let mut combined = id_to_bytes[usize::from(left)].clone();
                combined.extend_from_slice(&id_to_bytes[usize::from(right)]);
                id_to_bytes[new_idx] = combined;
            }
            rank += 1;
        }

        Ok(Self {
            vocab_size,
            num_regular_tokens,
            special,
            id_to_bytes,
            merge_ranks,
        })
    }

    pub fn from_embedded() -> Result<Self, BpeError> {
        Self::from_str_contracts(crate::EMBEDDED_VOCAB_JSON, crate::EMBEDDED_MERGES_TXT)
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn num_regular_tokens(&self) -> usize {
        self.num_regular_tokens
    }

    pub fn special(&self) -> SpecialTokens {
        self.special
    }

    pub fn is_special(&self, id: u16) -> bool {
        id == self.special.pad
            || id == self.special.bos
            || id == self.special.eos
            || id == self.special.sep
            || id == self.special.doc
            || id == self.special.query
            || id == self.special.json
            || id == self.special.unk
    }

    pub fn token_bytes(&self, id: u16) -> Option<&[u8]> {
        self.id_to_bytes.get(usize::from(id)).map(Vec::as_slice)
    }

    pub fn build_lstrip_token_map(&self) -> Vec<u16> {
        let mut bytes_to_id: HashMap<&[u8], u16> = HashMap::with_capacity(self.num_regular_tokens);
        for tid in 0..self.num_regular_tokens {
            let b = self.id_to_bytes[tid].as_slice();
            if !b.is_empty() {
                bytes_to_id.entry(b).or_insert(tid as u16);
            }
        }
        let mut mapping: Vec<u16> = (0..self.vocab_size).map(|i| i as u16).collect();
        for tid in 0..self.num_regular_tokens {
            let b = self.id_to_bytes[tid].as_slice();
            if b.len() > 1 && b[0] == b' ' {
                if let Some(&exact) = bytes_to_id.get(&b[1..]) {
                    mapping[tid] = exact;
                }
            }
        }
        mapping
    }

    pub fn build_match_bucket_map(&self) -> Vec<i32> {
        let mut buckets: HashMap<Vec<u8>, i32> = HashMap::new();
        let mut mapping = vec![-1i32; self.vocab_size];
        for tid in 0..self.num_regular_tokens {
            if self.is_special(tid as u16) {
                continue;
            }
            let b = self.id_to_bytes[tid].as_slice();
            if b.is_empty() {
                continue;
            }
            let stripped = if b[0] == b' ' { &b[1..] } else { b };
            if stripped.len() < 2 {
                continue;
            }
            let has_alnum = stripped
                .iter()
                .any(|&c| c.is_ascii_alphanumeric() || c >= 0x80);
            if !has_alnum {
                continue;
            }
            let key: Vec<u8> = stripped.iter().map(|&c| c.to_ascii_lowercase()).collect();
            let next_id = buckets.len() as i32;
            let bid = *buckets.entry(key).or_insert(next_id);
            mapping[tid] = bid;
        }
        mapping
    }

    pub fn encode_chunk(&self, chunk: &str) -> Vec<u16> {
        let mut ids: Vec<u16> = chunk.as_bytes().iter().map(|&b| u16::from(b)).collect();
        while ids.len() >= 2 {
            let mut best: Option<(u32, u16, u16, u16)> = None;
            for pair in ids.windows(2) {
                let left = pair[0];
                let right = pair[1];
                if let Some(&(rank, new_id)) = self.merge_ranks.get(&(left, right)) {
                    match best {
                        Some((best_rank, _, _, _)) if rank >= best_rank => {}
                        _ => best = Some((rank, left, right, new_id)),
                    }
                }
            }
            match best {
                Some((_, left, right, new_id)) => {
                    ids = merge_sequence(&ids, left, right, new_id);
                }
                None => break,
            }
        }
        ids
    }

    pub fn encode(&self, text: &str) -> Vec<u16> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        for chunk in pretokenize_gpt4(text) {
            out.extend(self.encode_chunk(chunk));
        }
        out
    }

    pub fn encode_head_tail(&self, text: &str, head_tokens: usize, tail_tokens: usize) -> Vec<u16> {
        let ids = self.encode(text);
        let limit = head_tokens + tail_tokens;
        if ids.len() <= limit {
            return ids;
        }
        let mut out = Vec::with_capacity(limit);
        out.extend_from_slice(&ids[..head_tokens]);
        out.extend_from_slice(&ids[ids.len() - tail_tokens..]);
        out
    }

    pub fn decode(&self, ids: &[u16]) -> Result<String, BpeError> {
        let mut raw = Vec::new();
        for &id in ids {
            let bytes = self
                .id_to_bytes
                .get(usize::from(id))
                .ok_or(BpeError::UnknownToken(id))?;
            raw.extend_from_slice(bytes);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }

    pub fn decode_skip_special(&self, ids: &[u16]) -> Result<String, BpeError> {
        let mut raw = Vec::new();
        for &id in ids {
            if self.is_special(id) {
                continue;
            }
            let bytes = self
                .id_to_bytes
                .get(usize::from(id))
                .ok_or(BpeError::UnknownToken(id))?;
            raw.extend_from_slice(bytes);
        }
        Ok(String::from_utf8_lossy(&raw).into_owned())
    }
}
