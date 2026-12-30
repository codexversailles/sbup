use sbup_contracts::SharedBpeTokenizer;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReferenceDates {
    pub today: String,
    pub yesterday: String,
    pub week_start: String,
    pub month_start: String,
    pub prev_month_start: String,
    pub prev_month_end: String,
    pub year_start: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedPrompt {
    pub prompt_ids: Vec<u16>,
    pub copy_prefix_len: usize,
    pub prompt_text: String,
}

fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let m = i64::from(month);
    let d = i64::from(day);
    let y = year - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = y - era * 400;
    let mp = m + if m > 2 { -3 } else { 9 };
    let doy = (153 * mp + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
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
    (year, m as u32, d as u32)
}

fn fmt_ymd(y: i64, m: u32, d: u32) -> String {
    format!("{y:04}-{m:02}-{d:02}")
}

pub fn compute_reference_dates(today_iso: &str) -> ReferenceDates {
    let parts: Vec<&str> = today_iso.trim().split('-').collect();
    let (y, m, d) = if parts.len() == 3 {
        (
            parts[0].parse::<i64>().unwrap_or(2026),
            parts[1].parse::<u32>().unwrap_or(1).clamp(1, 12),
            parts[2].parse::<u32>().unwrap_or(1).clamp(1, 31),
        )
    } else {
        (2026, 1, 1)
    };
    let today_days = days_from_civil(y, m, d);
    let (yy, ym, yd) = civil_from_days(today_days - 1);
    let (wy, wm, wd) = civil_from_days(today_days - 7);
    let month_start_days = days_from_civil(y, m, 1);
    let (pey, pem, ped) = civil_from_days(month_start_days - 1);
    ReferenceDates {
        today: fmt_ymd(y, m, d),
        yesterday: fmt_ymd(yy, ym, yd),
        week_start: fmt_ymd(wy, wm, wd),
        month_start: fmt_ymd(y, m, 1),
        prev_month_start: fmt_ymd(pey, pem, 1),
        prev_month_end: fmt_ymd(pey, pem, ped),
        year_start: fmt_ymd(y, 1, 1),
    }
}

pub fn format_reference_line(today_iso: &str) -> String {
    let r = compute_reference_dates(today_iso);
    format!(
        "ref: d={} y={} w={} m={} p={}..{} yr={}",
        r.today, r.yesterday, r.week_start, r.month_start, r.prev_month_start, r.prev_month_end, r.year_start
    )
}

pub fn sanitize_prompt_field(text: &str, max_len: usize) -> String {
    let replaced: String = text
        .chars()
        .map(|c| {
            let code = c as u32;
            if code <= 0x1F || code == 0x7F || matches!(c, '(' | ')') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let collapsed = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed.chars().take(max_len).collect()
}

pub fn expand_when_preset(when: &str, today_iso: &str) -> (String, String) {
    let r = compute_reference_dates(today_iso);
    match when {
        "yesterday" => (r.yesterday.clone(), r.yesterday),
        "last_week" => (r.week_start, r.today),
        "this_month" => (r.month_start, r.today),
        "last_month" => (r.prev_month_start, r.prev_month_end),
        "this_year" => (r.year_start, r.today),
        y if y.len() == 4 && y.bytes().all(|b| b.is_ascii_digit()) => {
            (format!("{y}-01-01"), format!("{y}-12-31"))
        }
        _ => (r.today.clone(), r.today),
    }
}

pub fn sanitize_slot_display(text: &str, max_len: usize, keep_basename: bool) -> String {
    let replaced: String = text
        .chars()
        .map(|c| {
            let code = c as u32;
            if code <= 0x1F || code == 0x7F || matches!(c, '"' | '|' | '=' | ':' | '(' | ')') {
                ' '
            } else {
                c
            }
        })
        .collect();
    let cleaned = replaced.split_whitespace().collect::<Vec<_>>().join(" ");
    if keep_basename {
        if let Some((parent, base)) = cleaned.rsplit_once('/') {
            let parent_last = parent.rsplit('/').next().unwrap_or(parent);
            let short = if !parent_last.is_empty() {
                format!("{base} ({parent_last})")
            } else {
                base.to_string()
            };
            if short.chars().count() <= max_len {
                return short;
            }
            return base.chars().take(max_len).collect();
        }
    }
    cleaned.chars().take(max_len).collect()
}

pub fn format_prompt_parts(
    command: &str,
    file_slots: &[(String, String)],
    folder_slots: &[(String, String)],
    ambiguous_slots: &[String],
    today_iso: &str,
) -> (String, String) {
    let _ = today_iso;
    let clean_cmd = sanitize_prompt_field(command, 128);
    let cmd_words = clean_cmd.split_whitespace().collect::<Vec<_>>().join("|");
    let cmd_text = if !cmd_words.is_empty() {
        format!("user: {clean_cmd}\nw:{cmd_words}")
    } else {
        format!("user: {clean_cmd}")
    };

    let clean_ambig: Vec<&str> = ambiguous_slots
        .iter()
        .map(String::as_str)
        .filter(|s| !s.is_empty())
        .collect();
    let ambig_line = if clean_ambig.is_empty() {
        "ambig:-".to_string()
    } else {
        format!("ambig:{}", clean_ambig.join(","))
    };

    let d_parts: Vec<String> = folder_slots
        .iter()
        .take(8)
        .map(|(sid, fld)| format!("{}={sid}", sanitize_slot_display(fld, 24, false)))
        .collect();
    let f_parts: Vec<String> = file_slots
        .iter()
        .take(10)
        .map(|(sid, rel)| {
            let is_ambig = clean_ambig.iter().any(|a| *a == sid.as_str());
            let disp = if is_ambig {
                sanitize_slot_display(rel, 36, true)
            } else {
                let base = rel.rsplit('/').next().unwrap_or(rel);
                sanitize_slot_display(base, 32, false)
            };
            format!("{disp}={sid}")
        })
        .collect();
    let d_line = if d_parts.is_empty() {
        "-".to_string()
    } else {
        d_parts.join(" ")
    };
    let f_line = if f_parts.is_empty() {
        "-".to_string()
    } else {
        f_parts.join(" ")
    };
    let ctx_text = format!("{ambig_line}\nd:{d_line}\nf:{f_line}");
    (cmd_text, ctx_text)
}

pub fn encode_prompt(
    tokenizer: &SharedBpeTokenizer,
    command: &str,
    file_slots: &[(String, String)],
    folder_slots: &[(String, String)],
    ambiguous_slots: &[String],
    today_iso: &str,
    max_prompt_tokens: usize,
) -> EncodedPrompt {
    let (cmd_text, ctx_text) =
        format_prompt_parts(command, file_slots, folder_slots, ambiguous_slots, today_iso);
    let cmd_budget = max_prompt_tokens.saturating_sub(44).max(32).min(96);
    let mut cmd_ids = tokenizer.encode(&cmd_text);
    cmd_ids.truncate(cmd_budget);
    let ctx_budget = max_prompt_tokens
        .saturating_sub(cmd_ids.len() + 3)
        .max(32);
    let mut ctx_ids = tokenizer.encode(&ctx_text);
    ctx_ids.truncate(ctx_budget);

    let sp = tokenizer.special();
    let mut prompt_ids = Vec::with_capacity(cmd_ids.len() + ctx_ids.len() + 3);
    prompt_ids.push(sp.bos);
    prompt_ids.extend_from_slice(&cmd_ids);
    prompt_ids.push(sp.sep);
    prompt_ids.extend_from_slice(&ctx_ids);
    prompt_ids.push(sp.json);

    let copy_prefix_len = 1 + cmd_ids.len();
    let prompt_text = format!("{cmd_text}\n---\n{ctx_text}");
    EncodedPrompt {
        prompt_ids,
        copy_prefix_len,
        prompt_text,
    }
}
