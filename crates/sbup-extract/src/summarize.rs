use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;

const SUMMARY_STOPWORDS: &[&str] = &[
    "a", "about", "after", "all", "also", "an", "and", "any", "are", "as", "at", "be", "because",
    "been", "before", "between", "both", "but", "by", "can", "could", "did", "do", "does", "each",
    "for", "from", "had", "has", "have", "he", "her", "here", "him", "his", "how", "if", "in",
    "into", "is", "it", "its", "just", "may", "more", "most", "no", "not", "now", "of", "on", "one",
    "only", "or", "other", "our", "out", "over", "she", "should", "so", "some", "such", "than",
    "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "through",
    "to", "under", "up", "us", "very", "was", "we", "were", "what", "when", "where", "which",
    "while", "who", "will", "with", "would", "you", "your",
];

const ABBREVIATIONS: &[&str] = &[
    "dr.", "mr.", "mrs.", "ms.", "prof.", "inc.", "ltd.", "corp.", "jr.", "sr.", "vs.", "fig.",
    "no.", "vol.", "ch.", "sec.", "dept.", "est.", "approx.", "e.g.", "i.e.", "etc.", "u.s.",
    "a.m.", "p.m.", "jan.", "feb.", "mar.", "apr.", "jun.", "jul.", "aug.", "sep.", "sept.",
    "oct.", "nov.", "dec.",
];

fn word_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z0-9]+").expect("word_re"))
}

fn fact_re() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\$|€|£|php\s*\d|\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?%|\b\d{1,3}(?:,\d{3})+\b)")
            .expect("fact_re")
    })
}

fn ends_with_abbreviation(s: &str) -> bool {
    let last = s
        .split_whitespace()
        .last()
        .unwrap_or("")
        .to_ascii_lowercase();
    ABBREVIATIONS.contains(&last.as_str())
}

fn is_tabular_block(para: &str) -> bool {
    let lines: Vec<&str> = para.lines().filter(|l| !l.trim().is_empty()).collect();
    if lines.len() < 3 {
        return false;
    }
    let comma_lines = lines
        .iter()
        .filter(|l| l.chars().filter(|&c| c == ',').count() >= 2 || l.contains('\t'))
        .count();
    (comma_lines as f32 / lines.len() as f32) >= 0.60
}

fn clean_summary_input(text: &str) -> String {
    text.chars()
        .map(|ch| {
            if ch.is_control() && !matches!(ch, '\n' | '\r' | '\t') {
                ' '
            } else {
                ch
            }
        })
        .collect()
}

fn push_bounded_sentence(out: &mut Vec<String>, sent: String) {
    let trimmed = sent.trim();
    if trimmed.is_empty() {
        return;
    }
    if trimmed.chars().count() <= 480 {
        out.push(trimmed.to_string());
        return;
    }
    let mut cur = String::new();
    let mut cur_len = 0usize;
    let mut emitted = 0usize;
    for word in trimmed.split_whitespace() {
        let wlen = word.chars().count();
        if wlen > 120 {
            let clipped: String = word.chars().take(120).collect();
            if cur_len > 0 {
                out.push(format!("{cur}..."));
                emitted += 1;
                cur.clear();
                cur_len = 0;
                if emitted >= 12 {
                    return;
                }
            }
            out.push(format!("{clipped}..."));
            emitted += 1;
            if emitted >= 12 {
                return;
            }
            continue;
        }
        let add = if cur_len == 0 { wlen } else { wlen + 1 };
        if cur_len > 0 && cur_len + add > 280 {
            out.push(format!("{cur}..."));
            emitted += 1;
            cur.clear();
            cur_len = 0;
            if emitted >= 12 {
                return;
            }
        }
        if cur_len > 0 {
            cur.push(' ');
            cur_len += 1;
        }
        cur.push_str(word);
        cur_len += wlen;
    }
    if cur_len >= 20 && emitted < 12 {
        out.push(cur);
    }
}

fn split_sentences(text: &str) -> Vec<String> {
    let cleaned = clean_summary_input(text);
    let mut sentences = Vec::new();
    for para in cleaned.split("\n\n") {
        if is_tabular_block(para) {
            for line in para.lines() {
                let norm = line.split_whitespace().collect::<Vec<_>>().join(" ");
                if !norm.is_empty() {
                    push_bounded_sentence(&mut sentences, norm);
                }
            }
            continue;
        }
        let mut cur = String::new();
        let norm = para.split_whitespace().collect::<Vec<_>>().join(" ");
        let chars: Vec<char> = norm.chars().collect();
        let n = chars.len();
        let mut i = 0usize;
        while i < n {
            let ch = chars[i];
            cur.push(ch);
            let is_terminal = ch == '.' || ch == '!' || ch == '?';
            if is_terminal {
                let next_is_space_or_end = i + 1 >= n || chars[i + 1].is_whitespace();
                let prev_is_digit = i > 0 && chars[i - 1].is_ascii_digit();
                let next_is_digit = i + 1 < n && chars[i + 1].is_ascii_digit();
                let is_decimal = ch == '.' && prev_is_digit && next_is_digit;
                if next_is_space_or_end && !is_decimal && !ends_with_abbreviation(&cur) {
                    let trimmed = cur.trim().to_string();
                    if !trimmed.is_empty() {
                        push_bounded_sentence(&mut sentences, trimmed);
                    }
                    cur.clear();
                }
            }
            i += 1;
        }
        let tail = cur.trim().to_string();
        if !tail.is_empty() {
            push_bounded_sentence(&mut sentences, tail);
        }
    }
    sentences
}

fn content_tokens(s: &str) -> Vec<String> {
    word_re()
        .find_iter(s)
        .map(|m| m.as_str().to_ascii_lowercase())
        .filter(|tok| tok.len() >= 2 && !SUMMARY_STOPWORDS.contains(&tok.as_str()))
        .collect()
}

fn is_toc_or_heading_noise(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if lower.contains("table of contents")
        || lower.contains("list of figures")
        || lower.contains("list of tables")
        || lower.contains("http://")
        || lower.contains("https://")
    {
        return true;
    }
    let words: Vec<&str> = s.split_whitespace().collect();
    if words.len() >= 12 {
        let cap_words = words
            .iter()
            .filter(|w| w.chars().next().map(|c| c.is_uppercase()).unwrap_or(false))
            .count();
        if (cap_words as f32 / words.len() as f32) > 0.65 {
            return true;
        }
    }
    false
}

fn is_usable_sentence(s: &str) -> bool {
    let char_len = s.chars().count();
    if !(20..=480).contains(&char_len) {
        return false;
    }
    if is_toc_or_heading_noise(s) {
        return false;
    }
    let alpha = s.chars().filter(|c| c.is_alphabetic()).count();
    if alpha < 12 {
        return false;
    }
    (alpha as f32 / char_len as f32) >= 0.40
}

fn jaccard_sim(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count() as f64;
    let union = (a.len() + b.len()) as f64 - inter;
    if union <= 0.0 { 0.0 } else { inter / union }
}

pub fn summarize_text(title: &str, cleaned_text: &str, max_sentences: usize) -> Vec<String> {
    let limit = max_sentences.clamp(1, 7);
    let raw_sents = split_sentences(cleaned_text);
    if raw_sents.is_empty() {
        return Vec::new();
    }

    let mut punctuated_candidates: Vec<(usize, String, Vec<String>, HashSet<String>)> = Vec::new();
    let mut fallback_candidates: Vec<(usize, String, Vec<String>, HashSet<String>)> = Vec::new();
    for (idx, sent) in raw_sents.iter().enumerate() {
        if is_usable_sentence(sent) {
            let toks = content_tokens(sent);
            if toks.len() >= 3 {
                let set: HashSet<String> = toks.iter().cloned().collect();
                let ends_punct = matches!(sent.chars().last(), Some('.' | '!' | '?'));
                if ends_punct {
                    punctuated_candidates.push((idx, sent.clone(), toks, set));
                } else {
                    fallback_candidates.push((idx, sent.clone(), toks, set));
                }
            }
        }
    }
    let candidates = if punctuated_candidates.len() >= limit {
        punctuated_candidates
    } else {
        punctuated_candidates.extend(fallback_candidates);
        punctuated_candidates.sort_by_key(|(idx, _, _, _)| *idx);
        punctuated_candidates
    };
    if candidates.is_empty() {
        return raw_sents
            .into_iter()
            .filter_map(|s| {
                let clipped: String = s.chars().take(320).collect();
                let len = clipped.chars().count();
                let alpha = clipped.chars().filter(|c| c.is_alphabetic()).count();
                (alpha >= 5 && len > 0 && (alpha as f32 / len as f32) >= 0.35).then_some(clipped)
            })
            .take(limit)
            .collect();
    }
    if candidates.len() <= limit {
        return candidates.into_iter().map(|(_, s, _, _)| s).collect();
    }

    let n_sents = candidates.len() as f64;
    let mut doc_tf: HashMap<String, usize> = HashMap::new();
    let mut sent_df: HashMap<String, usize> = HashMap::new();
    for (_, _, toks, set) in &candidates {
        for t in toks {
            *doc_tf.entry(t.clone()).or_insert(0) += 1;
        }
        for t in set {
            *sent_df.entry(t.clone()).or_insert(0) += 1;
        }
    }

    let title_set: HashSet<String> = content_tokens(title).into_iter().collect();
    let mut base_scores: Vec<f64> = Vec::with_capacity(candidates.len());
    for (pos, (_, sent, toks, set)) in candidates.iter().enumerate() {
        let mut tfidf_sum = 0.0f64;
        for t in set {
            let tf = *doc_tf.get(t).unwrap_or(&1) as f64;
            let df = *sent_df.get(t).unwrap_or(&1) as f64;
            let idf = ((n_sents + 1.0) / (df + 0.5)).ln() + 1.0;
            tfidf_sum += (1.0 + tf.ln()) * idf;
        }
        let norm_tfidf = tfidf_sum / (toks.len() as f64).sqrt().max(1.0);

        let title_boost = if title_set.is_empty() {
            0.0
        } else {
            let hits = set.intersection(&title_set).count() as f64;
            (hits / title_set.len() as f64) * 1.4
        };
        let pos_boost = if pos == 0 {
            0.9
        } else if pos <= 2 {
            0.45
        } else if pos + 1 == candidates.len() {
            0.35
        } else {
            0.0
        };
        let fact_boost = (fact_re().find_iter(sent).count().min(3) as f64) * 0.25;
        base_scores.push(norm_tfidf + title_boost + pos_boost + fact_boost);
    }

    let max_base = base_scores
        .iter()
        .copied()
        .fold(0.0f64, f64::max)
        .max(1e-6);
    let norm_scores: Vec<f64> = base_scores.iter().map(|s| s / max_base).collect();

    let lambda = 0.72f64;
    let mut picked: Vec<usize> = Vec::with_capacity(limit);
    let mut used = vec![false; candidates.len()];

    for _ in 0..limit {
        let mut best_i = None;
        let mut best_mmr = f64::NEG_INFINITY;
        for i in 0..candidates.len() {
            if used[i] {
                continue;
            }
            let max_sim = picked
                .iter()
                .map(|&j| jaccard_sim(&candidates[i].3, &candidates[j].3))
                .fold(0.0f64, f64::max);
            let mmr = lambda * norm_scores[i] - (1.0 - lambda) * max_sim;
            if mmr > best_mmr {
                best_mmr = mmr;
                best_i = Some(i);
            }
        }
        if let Some(idx) = best_i {
            used[idx] = true;
            picked.push(idx);
        } else {
            break;
        }
    }

    picked.sort_unstable();
    picked
        .into_iter()
        .map(|i| candidates[i].1.clone())
        .collect()
}
