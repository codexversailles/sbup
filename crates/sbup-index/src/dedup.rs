use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use sbup_contracts::DedupRules;
use sbup_ntfs::compute_bytes_sha256;
use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

pub const CHAR_K: usize = 5;
pub const NUM_PERM: usize = 128;
const MERSENNE_PRIME: u64 = (1u64 << 61) - 1;
const MINHASH_SEED: u64 = 42;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedSketch {
    pub content_hash: String,
    pub normalized_hash: String,
    pub word_count: usize,
    pub minhash_u32: Vec<u8>,
    pub anchors: BTreeSet<String>,
    pub normalized_text: String,
}

#[derive(Debug, Clone)]
pub struct DedupItem {
    pub rel_path: String,
    pub size_bytes: u64,
    pub sha256: String,
    pub content_hash: String,
    pub sketch: Option<CachedSketch>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DuplicatePair {
    pub path_a: String,
    pub path_b: String,
    pub relation: String,
    pub reason: String,
    pub jaccard_char5: f64,
    pub max_containment: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DuplicateCluster {
    pub primary_path: String,
    pub duplicate_paths: Vec<String>,
    pub relation: String,
    pub reason: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DedupReport {
    pub clusters: Vec<DuplicateCluster>,
    pub pairs: Vec<DuplicatePair>,
    pub exact_pairs: usize,
    pub near_pairs: usize,
    pub partial_pairs: usize,
    pub template_siblings_blocked: usize,
    pub candidate_pairs_evaluated: usize,
}

fn permutations() -> &'static [(u64, u64); NUM_PERM] {
    static PERMS: OnceLock<[(u64, u64); NUM_PERM]> = OnceLock::new();
    PERMS.get_or_init(|| {
        let mut out = [(1u64, 0u64); NUM_PERM];
        let mut state = MINHASH_SEED.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut next_u64 = || {
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        for slot in &mut out {
            let a = (next_u64() % (MERSENNE_PRIME - 1)) + 1;
            let b = next_u64() % MERSENNE_PRIME;
            *slot = (a, b);
        }
        out
    })
}

pub fn normalize_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = true;
    for ch in text.nfkc() {
        for lc in ch.to_lowercase() {
            if lc.is_alphanumeric() || lc == '_' {
                out.push(lc);
                prev_space = false;
            } else if lc.is_whitespace() && !prev_space {
                out.push(' ');
                prev_space = true;
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

pub fn extract_fact_anchors(raw_text: &str) -> BTreeSet<String> {
    let nfkc: String = raw_text.nfkc().collect();
    let mut anchors = BTreeSet::new();

    let mut cur_tok = String::new();
    let mut has_digit = false;
    for ch in nfkc.chars() {
        if ch.is_ascii_alphanumeric() {
            if ch.is_ascii_digit() {
                has_digit = true;
            }
            cur_tok.push(ch.to_ascii_lowercase());
        } else if !cur_tok.is_empty() {
            if has_digit {
                anchors.insert(cur_tok.clone());
            }
            cur_tok.clear();
            has_digit = false;
        }
    }
    if !cur_tok.is_empty() && has_digit {
        anchors.insert(cur_tok);
    }

    let chars: Vec<char> = nfkc.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_uppercase()
            && i >= 2
            && chars[i - 1].is_whitespace()
            && matches!(
                chars[i - 2],
                'a'..='z' | '0'..='9' | ',' | ';' | ':' | '-' | '(' | ')'
            )
        {
            let mut j = i + 1;
            while j < chars.len() && chars[j].is_ascii_lowercase() {
                j += 1;
            }
            if j - i >= 3 {
                let word: String = chars[i..j].iter().map(|c| c.to_ascii_lowercase()).collect();
                anchors.insert(word);
            }
            i = j;
        } else {
            i += 1;
        }
    }
    anchors
}

pub fn char_shingles(normalized: &str, k: usize) -> HashSet<String> {
    if normalized.is_empty() {
        return HashSet::new();
    }
    let chars: Vec<char> = normalized.chars().collect();
    if chars.len() <= k {
        let mut s = HashSet::with_capacity(1);
        s.insert(normalized.to_string());
        return s;
    }
    let mut out = HashSet::with_capacity(chars.len() - k + 1);
    for w in chars.windows(k) {
        out.insert(w.iter().collect());
    }
    out
}

#[inline]
fn fast_shingle_hash32(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    h ^ (h >> 31)
}

#[inline]
fn mod_mersenne61(x: u128) -> u64 {
    let p = MERSENNE_PRIME as u128;
    let s = (x >> 61) + (x & p);
    let r = (s >> 61) + (s & p);
    if r >= p { (r - p) as u64 } else { r as u64 }
}

pub fn compute_minhash_u32(normalized: &str) -> [u32; NUM_PERM] {
    let mut sig = [u32::MAX; NUM_PERM];
    if normalized.is_empty() {
        return sig;
    }
    let chars: Vec<char> = normalized.chars().take(24_000).collect();
    let perms = permutations();
    let mut seen: HashSet<u64> = HashSet::with_capacity(chars.len().min(8192));
    let mut buf = [0u8; 32];

    let mut feed = |slice: &[char]| {
        let mut len = 0usize;
        for &ch in slice {
            let mut tmp = [0u8; 4];
            let encoded = ch.encode_utf8(&mut tmp).as_bytes();
            if len + encoded.len() <= buf.len() {
                buf[len..len + encoded.len()].copy_from_slice(encoded);
                len += encoded.len();
            }
        }
        let h64 = fast_shingle_hash32(&buf[..len]);
        if !seen.insert(h64) {
            return;
        }
        let hv = (h64 as u32) as u128;
        for (idx, &(a, c)) in perms.iter().enumerate() {
            let ph = mod_mersenne61((a as u128) * hv + (c as u128)) as u32;
            if ph < sig[idx] {
                sig[idx] = ph;
            }
        }
    };

    if chars.len() <= CHAR_K {
        feed(&chars);
    } else {
        for w in chars.windows(CHAR_K) {
            feed(w);
        }
    }
    sig
}

pub fn encode_minhash(sig: &[u32; NUM_PERM]) -> Vec<u8> {
    let mut out = Vec::with_capacity(NUM_PERM * 4);
    for &v in sig {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn decode_minhash(bytes: &[u8]) -> [u32; NUM_PERM] {
    let mut out = [u32::MAX; NUM_PERM];
    if bytes.len() == NUM_PERM * 4 {
        for (idx, chunk) in bytes.chunks_exact(4).enumerate() {
            out[idx] = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }
    out
}

pub fn serialize_anchors(anchors: &BTreeSet<String>) -> String {
    let vec: Vec<&str> = anchors.iter().map(String::as_str).collect();
    serde_json::to_string(&vec).unwrap_or_else(|_| "[]".to_string())
}

pub fn deserialize_anchors(raw_json: &str) -> BTreeSet<String> {
    if raw_json.trim().is_empty() {
        return BTreeSet::new();
    }
    serde_json::from_str::<Vec<String>>(raw_json)
        .unwrap_or_default()
        .into_iter()
        .collect()
}

pub fn build_cached_sketch(content_hash: &str, raw_text: &str) -> CachedSketch {
    let normalized = normalize_text(raw_text);
    let normalized_hash = compute_bytes_sha256(normalized.as_bytes());
    let word_count = if normalized.is_empty() {
        0
    } else {
        normalized.split(' ').count()
    };
    let sig = compute_minhash_u32(&normalized);
    let anchors = extract_fact_anchors(raw_text);
    CachedSketch {
        content_hash: content_hash.to_string(),
        normalized_hash,
        word_count,
        minhash_u32: encode_minhash(&sig),
        anchors,
        normalized_text: normalized,
    }
}

fn exact_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 1.0;
    }
    let inter = if a.len() <= b.len() {
        a.iter().filter(|x| b.contains(*x)).count()
    } else {
        b.iter().filter(|x| a.contains(*x)).count()
    };
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        (inter as f64) / (union as f64)
    }
}

fn exact_containment(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() {
        return if b.is_empty() { 1.0 } else { 0.0 };
    }
    let inter = a.iter().filter(|x| b.contains(*x)).count();
    (inter as f64) / (a.len() as f64)
}

fn word_multiset_eq(words_a: &[&str], words_b: &[&str]) -> bool {
    if words_a.is_empty() || words_a.len() != words_b.len() {
        return false;
    }
    let mut counts: HashMap<&str, i64> = HashMap::with_capacity(words_a.len());
    for &w in words_a {
        *counts.entry(w).or_insert(0) += 1;
    }
    for &w in words_b {
        let Some(slot) = counts.get_mut(w) else {
            return false;
        };
        *slot -= 1;
        if *slot < 0 {
            return false;
        }
    }
    counts.values().all(|&c| c == 0)
}

fn primary_sort_key(rel_path: &str) -> (u8, usize, String) {
    let lower = rel_path.to_lowercase();
    let deprioritized = u8::from(
        ["inbox", "download", "messy", "copy", "dup", "temp", "unsorted"]
            .iter()
            .any(|tok| lower.contains(tok)),
    );
    let depth = rel_path.matches('/').count();
    (deprioritized, depth, lower)
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        let mut root = x;
        while self.parent[root] != root {
            root = self.parent[root];
        }
        while self.parent[x] != root {
            let nxt = self.parent[x];
            self.parent[x] = root;
            x = nxt;
        }
        root
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

fn classify_text_pair(
    path_a: &str,
    sketch_a: &CachedSketch,
    path_b: &str,
    sketch_b: &CachedSketch,
    rules: &DedupRules,
) -> DuplicatePair {
    let t = &rules.thresholds;
    if sketch_a.normalized_hash == sketch_b.normalized_hash && sketch_a.word_count > 0 {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "exact_duplicate".to_string(),
            reason: "normalized_sha256_match".to_string(),
            jaccard_char5: 1.0,
            max_containment: 1.0,
        };
    }

    let words_a: Vec<&str> = if sketch_a.normalized_text.is_empty() {
        Vec::new()
    } else {
        sketch_a.normalized_text.split(' ').collect()
    };
    let words_b: Vec<&str> = if sketch_b.normalized_text.is_empty() {
        Vec::new()
    } else {
        sketch_b.normalized_text.split(' ').collect()
    };
    let c_a = char_shingles(&sketch_a.normalized_text, CHAR_K);
    let c_b = char_shingles(&sketch_b.normalized_text, CHAR_K);
    let j_char5 = exact_jaccard(&c_a, &c_b);
    let w_set_a: HashSet<String> = words_a.iter().map(|s| (*s).to_string()).collect();
    let w_set_b: HashSet<String> = words_b.iter().map(|s| (*s).to_string()).collect();
    let j_word1 = exact_jaccard(&w_set_a, &w_set_b);
    let c_max = exact_containment(&c_a, &c_b).max(exact_containment(&c_b, &c_a));
    let max_w = words_a.len().max(words_b.len());
    let w_ratio = if max_w == 0 {
        1.0
    } else {
        (words_a.len().min(words_b.len()) as f64) / (max_w as f64)
    };

    if word_multiset_eq(&words_a, &words_b) {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "near_duplicate".to_string(),
            reason: "word_multiset_reorder".to_string(),
            jaccard_char5: j_char5,
            max_containment: c_max,
        };
    }

    if c_max >= t.wrapper_containment_char5 && w_ratio >= t.partial_max_word_ratio {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "near_duplicate".to_string(),
            reason: "boilerplate_wrapper_containment".to_string(),
            jaccard_char5: j_char5,
            max_containment: c_max,
        };
    }

    if c_max >= t.partial_containment_char5
        && w_ratio < t.partial_max_word_ratio
        && j_char5 >= t.partial_min_jaccard_char5
    {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "partial_overlap".to_string(),
            reason: "asymmetric_containment_threshold".to_string(),
            jaccard_char5: j_char5,
            max_containment: c_max,
        };
    }

    let anchors_present = !sketch_a.anchors.is_empty() || !sketch_b.anchors.is_empty();
    let anchors_match = sketch_a.anchors == sketch_b.anchors;

    if j_char5 >= t.near_jaccard_char5
        && j_word1 >= t.near_jaccard_word1
        && (!anchors_present || anchors_match)
    {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "near_duplicate".to_string(),
            reason: "fact_consistent_near_duplicate".to_string(),
            jaccard_char5: j_char5,
            max_containment: c_max,
        };
    }

    if j_char5 >= t.template_guard_min_char5 && anchors_present && !anchors_match {
        return DuplicatePair {
            path_a: path_a.to_string(),
            path_b: path_b.to_string(),
            relation: "template_sibling".to_string(),
            reason: "template_anchor_divergence".to_string(),
            jaccard_char5: j_char5,
            max_containment: c_max,
        };
    }

    DuplicatePair {
        path_a: path_a.to_string(),
        path_b: path_b.to_string(),
        relation: "unrelated".to_string(),
        reason: "below_thresholds".to_string(),
        jaccard_char5: j_char5,
        max_containment: c_max,
    }
}

fn band_hash(sig: &[u32; NUM_PERM], band: usize, rows: usize) -> u64 {
    let start = band * rows;
    let mut buf = Vec::with_capacity(rows * 4);
    for &v in &sig[start..start + rows] {
        buf.extend_from_slice(&v.to_le_bytes());
    }
    let h = blake3::hash(&buf);
    let b = h.as_bytes();
    u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
}

pub fn detect_duplicates(items: &[DedupItem], rules: &DedupRules) -> DedupReport {
    if items.len() < 2 {
        return DedupReport {
            clusters: Vec::new(),
            pairs: Vec::new(),
            exact_pairs: 0,
            near_pairs: 0,
            partial_pairs: 0,
            template_siblings_blocked: 0,
            candidate_pairs_evaluated: 0,
        };
    }

    let mut uf = UnionFind::new(items.len());
    let mut pair_verdicts: BTreeMap<(usize, usize), DuplicatePair> = BTreeMap::new();

    let mut size_buckets: HashMap<u64, Vec<usize>> = HashMap::new();
    for (idx, it) in items.iter().enumerate() {
        if it.size_bytes > 0 && !it.sha256.is_empty() {
            size_buckets.entry(it.size_bytes).or_default().push(idx);
        }
    }
    for bucket in size_buckets.values() {
        if bucket.len() < 2 {
            continue;
        }
        let mut sha_groups: HashMap<&str, Vec<usize>> = HashMap::new();
        for &idx in bucket {
            sha_groups
                .entry(items[idx].sha256.as_str())
                .or_default()
                .push(idx);
        }
        for mut group in sha_groups.into_values() {
            if group.len() < 2 {
                continue;
            }
            group.sort_by_key(|&i| primary_sort_key(&items[i].rel_path));
            let anchor = group[0];
            for &other in &group[1..] {
                let (lo, hi) = if items[anchor].rel_path <= items[other].rel_path {
                    (anchor, other)
                } else {
                    (other, anchor)
                };
                pair_verdicts.insert(
                    (lo.min(hi), lo.max(hi)),
                    DuplicatePair {
                        path_a: items[lo].rel_path.clone(),
                        path_b: items[hi].rel_path.clone(),
                        relation: "exact_duplicate".to_string(),
                        reason: "raw_sha256_match".to_string(),
                        jaccard_char5: 1.0,
                        max_containment: 1.0,
                    },
                );
                uf.union(anchor, other);
            }
        }
    }

    let text_indices: Vec<usize> = items
        .iter()
        .enumerate()
        .filter_map(|(i, it)| {
            it.sketch
                .as_ref()
                .filter(|s| s.word_count >= 5)
                .map(|_| i)
        })
        .collect();

    let mut candidate_pairs: BTreeSet<(usize, usize)> = BTreeSet::new();

    let mut norm_buckets: HashMap<&str, Vec<usize>> = HashMap::new();
    for &idx in &text_indices {
        if let Some(ref sk) = items[idx].sketch {
            norm_buckets
                .entry(sk.normalized_hash.as_str())
                .or_default()
                .push(idx);
        }
    }
    for group in norm_buckets.values() {
        if group.len() >= 2 {
            let anchor = group[0];
            for &other in &group[1..] {
                candidate_pairs.insert((anchor.min(other), anchor.max(other)));
            }
        }
    }

    if text_indices.len() >= 2 {
        let mut lsh_16x8: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
        let mut lsh_32x4: HashMap<(usize, u64), Vec<usize>> = HashMap::new();
        for &idx in &text_indices {
            if let Some(ref sk) = items[idx].sketch {
                let sig = decode_minhash(&sk.minhash_u32);
                for band in 0..16 {
                    let h = band_hash(&sig, band, 8);
                    lsh_16x8.entry((band, h)).or_default().push(idx);
                }
                for band in 0..32 {
                    let h = band_hash(&sig, band, 4);
                    lsh_32x4.entry((band, h)).or_default().push(idx);
                }
            }
        }
        for table in [&lsh_16x8, &lsh_32x4] {
            for bucket in table.values() {
                if bucket.len() < 2 || bucket.len() > 256 {
                    continue;
                }
                for i in 0..bucket.len() {
                    for j in (i + 1)..bucket.len() {
                        let a = bucket[i];
                        let b = bucket[j];
                        let key = (a.min(b), a.max(b));
                        if !pair_verdicts.contains_key(&key) {
                            candidate_pairs.insert(key);
                        }
                    }
                }
            }
        }
    }

    let mut evaluated = pair_verdicts.len();
    for (idx_a, idx_b) in candidate_pairs {
        if pair_verdicts.contains_key(&(idx_a, idx_b)) {
            continue;
        }
        let (Some(ref sk_a), Some(ref sk_b)) = (&items[idx_a].sketch, &items[idx_b].sketch) else {
            continue;
        };
        let (pa, sa, pb, sb) = if items[idx_a].rel_path <= items[idx_b].rel_path {
            (&items[idx_a].rel_path, sk_a, &items[idx_b].rel_path, sk_b)
        } else {
            (&items[idx_b].rel_path, sk_b, &items[idx_a].rel_path, sk_a)
        };
        let verdict = classify_text_pair(pa, sa, pb, sb, rules);
        evaluated += 1;
        if verdict.relation == "exact_duplicate" || verdict.relation == "near_duplicate" {
            uf.union(idx_a, idx_b);
        }
        pair_verdicts.insert((idx_a, idx_b), verdict);
    }

    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for idx in 0..items.len() {
        let root = uf.find(idx);
        groups.entry(root).or_default().push(idx);
    }

    let mut clusters: Vec<DuplicateCluster> = Vec::new();
    for mut members in groups.into_values() {
        if members.len() < 2 {
            continue;
        }
        members.sort_by_key(|&i| primary_sort_key(&items[i].rel_path));
        let member_set: HashSet<usize> = members.iter().copied().collect();
        let cluster_verdicts: Vec<&DuplicatePair> = pair_verdicts
            .iter()
            .filter_map(|((a, b), v)| {
                (member_set.contains(a)
                    && member_set.contains(b)
                    && (v.relation == "exact_duplicate" || v.relation == "near_duplicate"))
                    .then_some(v)
            })
            .collect();
        let rel = if !cluster_verdicts.is_empty()
            && cluster_verdicts
                .iter()
                .all(|v| v.relation == "exact_duplicate")
        {
            "exact_duplicate"
        } else {
            "near_duplicate"
        };
        let reason = cluster_verdicts
            .first()
            .map(|v| v.reason.clone())
            .unwrap_or_else(|| "cluster_match".to_string());
        clusters.push(DuplicateCluster {
            primary_path: items[members[0]].rel_path.clone(),
            duplicate_paths: members[1..]
                .iter()
                .map(|&i| items[i].rel_path.clone())
                .collect(),
            relation: rel.to_string(),
            reason,
        });
    }
    clusters.sort_by(|a, b| {
        a.primary_path
            .to_lowercase()
            .cmp(&b.primary_path.to_lowercase())
    });

    let mut all_pairs: Vec<DuplicatePair> = pair_verdicts.into_values().collect();
    all_pairs.sort_by(|a, b| (&a.path_a, &a.path_b).cmp(&(&b.path_a, &b.path_b)));

    let exact_pairs = all_pairs
        .iter()
        .filter(|v| v.relation == "exact_duplicate")
        .count();
    let near_pairs = all_pairs
        .iter()
        .filter(|v| v.relation == "near_duplicate")
        .count();
    let partial_pairs = all_pairs
        .iter()
        .filter(|v| v.relation == "partial_overlap")
        .count();
    let template_siblings_blocked = all_pairs
        .iter()
        .filter(|v| v.relation == "template_sibling")
        .count();

    DedupReport {
        clusters,
        pairs: all_pairs,
        exact_pairs,
        near_pairs,
        partial_pairs,
        template_siblings_blocked,
        candidate_pairs_evaluated: evaluated,
    }
}
