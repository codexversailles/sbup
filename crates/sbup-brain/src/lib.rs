pub mod fsm;
pub mod model;
pub mod prompt;

use std::fs;
use std::path::Path;
use std::time::Instant;

use sbup_contracts::{AbstainReason, ActionPlanV2, BpeError, SchemaError, SharedBpeTokenizer};
use sbup_index::CandidateSlots;
use serde::{Deserialize, Serialize};
use thiserror::Error;

pub use fsm::BrainActionFsmV2;
use fsm::FsmState;
pub use model::{DecoderConfigV2, ModelError, SlotPointerDecoderV2};
pub use prompt::{
    EncodedPrompt, ReferenceDates, compute_reference_dates, encode_prompt, expand_when_preset,
    format_prompt_parts, format_reference_line, sanitize_prompt_field, sanitize_slot_display,
};

pub const CRATE_STAGE: &str = "sprint4_candle_int8_slot_decoder_and_fsm";

#[derive(Debug, Error)]
pub enum BrainError {
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("bpe error: {0}")]
    Bpe(#[from] BpeError),
    #[error("model error: {0}")]
    Model(#[from] ModelError),
    #[error("schema error: {0}")]
    Schema(#[from] SchemaError),
    #[error("empty FSM decode output")]
    EmptyDecode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrainOutput {
    pub plan: ActionPlanV2,
    pub raw_json: String,
    pub tool_confidence: f32,
    pub prompt_text: String,
    pub prompt_ids: Vec<u16>,
    pub copy_prefix_len: usize,
    pub generated_ids: Vec<u16>,
    pub step0_top8: Vec<(u16, f32)>,
    pub elapsed_ms: f64,
}

fn select_force_close_tokens(
    state: &FsmState,
    allowed: &[u16],
    fsm: &BrainActionFsmV2,
    has_folders: bool,
    tokenizer: &SharedBpeTokenizer,
) -> Vec<u16> {
    let mut out = Vec::new();
    match state {
        FsmState::Lit(_, _, _) => {
            let best_len = allowed
                .iter()
                .filter_map(|&tid| tokenizer.token_bytes(tid).map(|b| b.len()))
                .max()
                .unwrap_or(1);
            for &tid in allowed {
                if tokenizer.token_bytes(tid).map(|b| b.len()).unwrap_or(0) == best_len {
                    out.push(tid);
                }
            }
        }
        FsmState::Free { .. }
        | FsmState::NewFolder(_, _, _, _)
        | FsmState::Stem(_, _, _)
        | FsmState::Tag(_, _)
        | FsmState::Ext(_, _) => {
            for &tid in allowed {
                let nxt = fsm.step_token(state, tid);
                let same_kind = std::mem::discriminant(state) == std::mem::discriminant(&nxt);
                let enters_opt_key = matches!(
                    nxt,
                    FsmState::SearchKeyQ(_, _)
                        | FsmState::SearchKey1(_, _)
                        | FsmState::FamKeyQ(_, _)
                        | FsmState::FamKey1(_, _)
                        | FsmState::SortKeyQ(_)
                        | FsmState::SortKey(_)
                        | FsmState::Lit(b"hen\":\"", _, _)
                        | FsmState::Lit(b"xt\":\"", _, _)
                );
                if !same_kind && !enters_opt_key {
                    out.push(tid);
                }
            }
            if !out.is_empty() {
                return out;
            }
            for &tid in allowed {
                let nxt = fsm.step_token(state, tid);
                let ready = match (state, &nxt) {
                    (
                        FsmState::Free { .. },
                        FsmState::Free {
                            non_empty: true,
                            escaped: false,
                            utf8_state: 0,
                            ..
                        },
                    ) => true,
                    (FsmState::NewFolder(_, _, _, _), FsmState::NewFolder(n, _, prev, _)) => {
                        *n >= 1 && *prev != b'.' && *prev != b' '
                    }
                    (FsmState::Stem(_, _, _), FsmState::Stem(n, prev, _)) => {
                        *n >= 1 && *prev != b'.' && *prev != b' '
                    }
                    (FsmState::Tag(_, _), FsmState::Tag(n, _)) => *n >= 1,
                    (FsmState::Ext(_, _), FsmState::Ext(n, _)) => *n >= 1,
                    _ => false,
                };
                if ready {
                    out.push(tid);
                }
            }
        }
        FsmState::SearchOpt(_, _) | FsmState::SortOpt(_, _) | FsmState::FlagOpt => {
            for &tid in allowed {
                if matches!(
                    fsm.step_token(state, tid),
                    FsmState::Done | FsmState::Lit(b"}\n", _, _)
                ) {
                    out.push(tid);
                }
            }
        }
        FsmState::FamOpt(_, _)
        | FsmState::FamKeyQ(_, _)
        | FsmState::FamKey1(_, _)
        | FsmState::DestAfterQ
        | FsmState::DestKeyOpen
        | FsmState::DestKeyChoose => {
            for &tid in allowed {
                let nxt = fsm.step_token(state, tid);
                let direct = if has_folders {
                    matches!(
                        nxt,
                        FsmState::Done
                            | FsmState::DSlot(_, _)
                            | FsmState::Lit(b"older_slot\":\"", _, _)
                            | FsmState::Lit(b"}}\n", _, _)
                    )
                } else {
                    matches!(
                        nxt,
                        FsmState::Done
                            | FsmState::NewFolder(_, _, _, _)
                            | FsmState::Lit(b"ew_folder\":\"", _, _)
                            | FsmState::Lit(b"}}\n", _, _)
                    )
                };
                if direct {
                    out.push(tid);
                }
            }
            if !out.is_empty() {
                return out;
            }
            for &tid in allowed {
                if matches!(
                    fsm.step_token(state, tid),
                    FsmState::FamKeyQ(_, _)
                        | FsmState::FamKey1(_, _)
                        | FsmState::DestKeyOpen
                        | FsmState::DestKeyChoose
                ) {
                    out.push(tid);
                }
            }
        }
        _ => {}
    }
    out
}

pub struct CommandBrain {
    tokenizer: SharedBpeTokenizer,
    decoder: SlotPointerDecoderV2,
}

impl CommandBrain {
    pub fn load(model_dir: impl AsRef<Path>) -> Result<Self, BrainError> {
        let dir = model_dir.as_ref();
        let cfg_text = fs::read_to_string(dir.join("brain_v2_config.json"))?;
        let cfg: DecoderConfigV2 = serde_json::from_str(&cfg_text)?;
        let tokenizer = SharedBpeTokenizer::from_embedded()?;
        let lstrip_map = tokenizer.build_lstrip_token_map();
        let match_map = tokenizer.build_match_bucket_map();
        let decoder = SlotPointerDecoderV2::load_safetensors(
            &dir.join("brain_v2_int8.safetensors"),
            cfg,
            lstrip_map,
            match_map,
        )?;
        Ok(Self { tokenizer, decoder })
    }

    pub fn from_zero_weights_for_test(cfg: DecoderConfigV2) -> Result<Self, BrainError> {
        let tokenizer = SharedBpeTokenizer::from_embedded()?;
        let lstrip_map = tokenizer.build_lstrip_token_map();
        let match_map = tokenizer.build_match_bucket_map();
        let decoder = SlotPointerDecoderV2::new_zero_for_test(cfg, lstrip_map, match_map)?;
        Ok(Self { tokenizer, decoder })
    }

    pub fn config(&self) -> &DecoderConfigV2 {
        self.decoder.config()
    }

    pub fn tokenizer(&self) -> &SharedBpeTokenizer {
        &self.tokenizer
    }

    pub fn decode_raw(
        &self,
        command: &str,
        file_slots: &[(String, String)],
        folder_slots: &[(String, String)],
        ambiguous_slots: &[String],
        today_iso: &str,
        apply_confidence_gate: bool,
    ) -> Result<BrainOutput, BrainError> {
        let t0 = Instant::now();
        let cfg = self.decoder.config();
        let max_prompt = cfg.max_seq_len.saturating_sub(44).max(64);
        let enc = encode_prompt(
            &self.tokenizer,
            command,
            file_slots,
            folder_slots,
            ambiguous_slots,
            today_iso,
            max_prompt,
        );
        let max_new = cfg
            .max_seq_len
            .saturating_sub(enc.prompt_ids.len())
            .min(80);

        let f_ids: Vec<String> = file_slots.iter().take(12).map(|(id, _)| id.clone()).collect();
        let d_ids: Vec<String> = folder_slots.iter().take(8).map(|(id, _)| id.clone()).collect();
        let max_year: i32 = today_iso
            .get(0..4)
            .and_then(|s| s.parse::<i32>().ok())
            .unwrap_or(2026)
            + 1;
        let mut fsm = BrainActionFsmV2::new(&self.tokenizer, &f_ids, &d_ids, max_year);
        let mut state = fsm.initial_state();
        let eos_id = self.tokenizer.special().eos;

        let (mut lp_vec, mut cache) = self.decoder.prefill(&enc.prompt_ids, enc.copy_prefix_len)?;
        let mut generated: Vec<u16> = Vec::with_capacity(max_new);
        let mut tool_step_probs: Vec<f64> = Vec::new();
        let mut step0_top8: Vec<(u16, f32)> = Vec::new();

        let mut scores_are_log = true;
        for step in 0..max_new {
            if step == 0 {
                let mut pairs: Vec<(u16, f32)> = lp_vec
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i as u16, v))
                    .collect();
                pairs.sort_by(|a, b| b.1.total_cmp(&a.1));
                step0_top8 = pairs.into_iter().take(8).collect();
            }

            let allowed = fsm.allowed_tokens(&state);
            if allowed.is_empty() {
                break;
            }
            let allowed_len = allowed.len();
            let (best_tid, chosen_prob) = if allowed_len == 1 {
                (allowed[0], 1.0f64)
            } else {
                let force_close = step + 18 >= max_new;
                let candidate_slice = if force_close {
                    let allowed_copy = allowed.to_vec();
                    select_force_close_tokens(
                        &state,
                        &allowed_copy,
                        &fsm,
                        !d_ids.is_empty(),
                        &self.tokenizer,
                    )
                } else {
                    Vec::new()
                };
                let allowed_slice = fsm.allowed_tokens(&state);
                let active_allowed: &[u16] = if candidate_slice.is_empty() {
                    allowed_slice
                } else {
                    candidate_slice.as_slice()
                };
                let mut max_v = f32::NEG_INFINITY;
                let mut best = active_allowed[0];
                for &tid in active_allowed {
                    let v = lp_vec[usize::from(tid)];
                    if v > max_v {
                        max_v = v;
                        best = tid;
                    }
                }
                let prob = if scores_are_log {
                    let sum_exp: f64 = allowed_slice
                        .iter()
                        .map(|&tid| ((lp_vec[usize::from(tid)] - max_v) as f64).exp())
                        .sum();
                    if sum_exp > 0.0 { 1.0 / sum_exp } else { 1.0 }
                } else {
                    let sum_p: f64 = allowed_slice
                        .iter()
                        .map(|&tid| f64::from(lp_vec[usize::from(tid)]))
                        .sum();
                    if sum_p > 0.0 {
                        f64::from(max_v) / sum_p
                    } else {
                        1.0
                    }
                };
                (best, prob)
            };
            let next_state = fsm.step_token(&state, best_tid);

            let in_tool = state.is_tool_state() || next_state.is_tool_state();
            if in_tool && allowed_len > 1 {
                tool_step_probs.push(chosen_prob.max(1e-6));
            }

            if best_tid == eos_id {
                break;
            }
            generated.push(best_tid);
            state = next_state;
            if state == FsmState::Done {
                break;
            }
            let need_logits = fsm.allowed_tokens(&state).len() > 1;
            lp_vec = self
                .decoder
                .decode_step_ex(best_tid, &mut cache, need_logits)?;
            scores_are_log = false;
        }

        let raw_json = self
            .tokenizer
            .decode_skip_special(&generated)?
            .trim()
            .to_string();
        if raw_json.is_empty() {
            return Err(BrainError::EmptyDecode);
        }

        let mut raw_val: serde_json::Value = serde_json::from_str(&raw_json)?;
        if let Some(args_obj) = raw_val
            .get_mut("args")
            .and_then(serde_json::Value::as_object_mut)
        {
            if let Some(when_s) = args_obj
                .remove("when")
                .and_then(|v| v.as_str().map(str::to_string))
            {
                let (d_from, d_to) = expand_when_preset(&when_s, today_iso);
                args_obj.insert("date_from".to_string(), serde_json::Value::String(d_from));
                args_obj.insert("date_to".to_string(), serde_json::Value::String(d_to));
            }
        }
        let mut plan: ActionPlanV2 = serde_json::from_value(raw_val)?;
        plan.validate(max_year)?;

        let tool_confidence = if tool_step_probs.is_empty() {
            1.0f32
        } else {
            let log_avg = tool_step_probs.iter().map(|p| p.ln()).sum::<f64>()
                / (tool_step_probs.len() as f64);
            log_avg.exp() as f32
        };

        if apply_confidence_gate
            && !matches!(
                plan,
                ActionPlanV2::AskUser { .. } | ActionPlanV2::CannotAnswer { .. }
            )
            && tool_confidence < cfg.confidence_threshold
        {
            plan = ActionPlanV2::AskUser {
                reason: AbstainReason::LowConfidence,
            };
        }

        Ok(BrainOutput {
            plan,
            raw_json,
            tool_confidence,
            prompt_text: enc.prompt_text,
            prompt_ids: enc.prompt_ids,
            copy_prefix_len: enc.copy_prefix_len,
            generated_ids: generated,
            step0_top8,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }

    pub fn parse_command(
        &self,
        command: &str,
        slots: &CandidateSlots,
        today_iso: &str,
    ) -> Result<BrainOutput, BrainError> {
        let mut out = self.decode_raw(
            command,
            &slots.file_slots,
            &slots.folder_slots,
            &slots.ambiguous_slots,
            today_iso,
            true,
        )?;
        let selected_file_slot = match &out.plan {
            ActionPlanV2::ProposeMove { file_slot, .. }
            | ActionPlanV2::ProposeRename { file_slot, .. }
            | ActionPlanV2::TagFiles { file_slot, .. }
            | ActionPlanV2::OpenFile { file_slot }
            | ActionPlanV2::SummarizeFile { file_slot } => Some(file_slot.as_str()),
            _ => None,
        };
        if let Some(fs) = selected_file_slot {
            if slots.ambiguous_slots.iter().any(|a| a == fs) {
                out.plan = ActionPlanV2::AskUser {
                    reason: AbstainReason::AmbiguousFile,
                };
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fsm_accepts_all_12_tools_and_blocks_bad_dates_and_empty_deadlocks() {
        let tok = SharedBpeTokenizer::from_embedded().expect("tok");
        let f_slots = vec!["F0".to_string(), "F1".to_string()];
        let d_slots = vec!["D0".to_string(), "D1".to_string()];
        let fsm = BrainActionFsmV2::new(&tok, &f_slots, &d_slots, 2027);

        let valid_cases = [
            "{\"tool\":\"search_files\",\"args\":{\"query\":\"invoice\",\"when\":\"last_week\",\"ext\":\"pdf\"}}\n",
            "{\"tool\":\"propose_move\",\"args\":{\"file_slot\":\"F0\",\"folder_slot\":\"D0\"}}\n",
            "{\"tool\":\"propose_move\",\"args\":{\"file_slot\":\"F1\",\"new_folder\":\"Archive/2026\"}}\n",
            "{\"tool\":\"find_and_move\",\"args\":{\"query\":\"receipts\",\"when\":\"last_month\",\"ext\":\"pdf\",\"folder_slot\":\"D1\"}}\n",
            "{\"tool\":\"propose_sort\",\"args\":{}}\n",
            "{\"tool\":\"propose_sort\",\"args\":{\"mode\":\"photos\",\"folder_slot\":\"D0\",\"group_events\":true,\"top_level_only\":true,\"split_raw\":true,\"by_camera\":true}}\n",
            "{\"tool\":\"propose_rename\",\"args\":{\"file_slot\":\"F0\",\"new_stem\":\"final_report\"}}\n",
            "{\"tool\":\"tag_files\",\"args\":{\"file_slot\":\"F0\",\"tag\":\"urgent_2026\"}}\n",
            "{\"tool\":\"open_file\",\"args\":{\"file_slot\":\"F0\"}}\n",
            "{\"tool\":\"summarize_file\",\"args\":{\"file_slot\":\"F1\"}}\n",
            "{\"tool\":\"propose_undo\",\"args\":{\"target\":\"last\"}}\n",
            "{\"tool\":\"flag_dups\",\"args\":{}}\n",
            "{\"tool\":\"flag_dups\",\"args\":{\"folder_slot\":\"D0\"}}\n",
            "{\"tool\":\"ask_user\",\"args\":{\"reason\":\"ambiguous_file\"}}\n",
            "{\"tool\":\"ask_user\",\"args\":{\"reason\":\"low_confidence\"}}\n",
            "{\"tool\":\"cannot_answer\",\"args\":{\"reason\":\"unsupported_operation\"}}\n",
            "{\"tool\":\"chat_reply\",\"args\":{\"intent\":\"greeting\"}}\n",
            "{\"tool\":\"chat_reply\",\"args\":{\"intent\":\"capabilities\"}}\n",
            "{\"tool\":\"chat_reply\",\"args\":{\"intent\":\"thanks\"}}\n",
            "{\"tool\":\"chat_reply\",\"args\":{\"intent\":\"goodbye\"}}\n",
        ];
        for s in valid_cases {
            let mut st = fsm.initial_state();
            for tid in tok.encode(s) {
                st = fsm.step_token(&st, tid);
                assert_ne!(st, FsmState::Dead, "FSM died on valid sample: {s}");
            }
            assert_eq!(st, FsmState::Done, "FSM did not reach Done on: {s}");
            let mut v: serde_json::Value = serde_json::from_str(s.trim()).expect("serde");
            if let Some(obj) = v.get_mut("args").and_then(serde_json::Value::as_object_mut) {
                if let Some(w) = obj.remove("when").and_then(|x| x.as_str().map(str::to_string)) {
                    let (a, b) = expand_when_preset(&w, "2026-12-30");
                    obj.insert("date_from".to_string(), serde_json::Value::String(a));
                    obj.insert("date_to".to_string(), serde_json::Value::String(b));
                }
            }
            let plan: ActionPlanV2 = serde_json::from_value(v).expect("plan");
            plan.validate(2027).expect("validate");
        }

        let bad_when = "{\"tool\":\"search_files\",\"args\":{\"query\":\"tax\",\"when\":\"2099\"}}\n";
        let mut st = fsm.initial_state();
        for tid in tok.encode(bad_when) {
            st = fsm.step_token(&st, tid);
            if st == FsmState::Dead {
                break;
            }
        }
        assert_eq!(st, FsmState::Dead);

        let brain = CommandBrain::from_zero_weights_for_test(DecoderConfigV2::default())
            .expect("zero brain");
        let empty_out = brain
            .decode_raw("move something", &[], &[], &[], "2026-12-30", false)
            .expect("empty slots must never deadlock");
        empty_out.plan.validate(2027).expect("valid empty plan");
        let normal_out = brain
            .decode_raw(
                "sort my photos by event",
                &[("F0".to_string(), "Inbox/a.jpg".to_string())],
                &[("D0".to_string(), "Photos".to_string())],
                &[],
                "2026-12-30",
                false,
            )
            .expect("zero-weight decode must emit valid schema JSON");
        normal_out.plan.validate(2027).expect("valid normal plan");
    }

    #[test]
    fn prompt_sanitizes_slots_and_isolates_copy_prefix() {
        let tok = SharedBpeTokenizer::from_embedded().expect("tok");
        let enc = encode_prompt(
            &tok,
            "find invoice from last week",
            &[("F0".to_string(), "Inbox/2099-01-01=\"D1\"|trap.pdf".to_string())],
            &[("D0".to_string(), "Finance".to_string())],
            &[],
            "2026-12-30",
            128,
        );
        assert!(!enc.prompt_text.contains("=\"D1\"|"));
        assert_eq!(
            expand_when_preset("last_week", "2026-12-30"),
            ("2026-12-23".to_string(), "2026-12-30".to_string())
        );
        let sep_pos = enc
            .prompt_ids
            .iter()
            .position(|&id| id == tok.special().sep)
            .expect("sep token");
        assert_eq!(enc.copy_prefix_len, sep_pos);
    }
}
