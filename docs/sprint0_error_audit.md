# Sbup Sprint 0: Diagnostic Failure Audit (Stage 4 & Stage 5)

Baseline diagnostic run on `2026-12-29` against the existing frozen self-built models before building Sbup's v2 models.

## 1. Command Model Audit (`mini-file-action-lm`, `2.28 MB` INT8)

### Headline Discovery: `95.3%` of Unseen Errors and `100%` of Golden Errors Are Pure String-Spelling Artifacts

The model already understands **what tool the user wants** (`90.4%` after post-grounding, `98.4%` before post-grounding turns misspelled filenames into `ask_user(missing_file)`). Almost every miss comes from asking a tiny `2.34M` decoder to spell unseen filenames, nested folder paths, or multi-word search queries byte-by-byte.

#### 500 Unseen Commands (`test_unseen_500`)
- **Overall Exact Match:** `66.0%` (`330 / 500`)
- **Overall Tool Accuracy (post-grounding):** `90.4%` (`452 / 500`)
- **False Action Rate on Abstention Requests:** `4.55%` (`7 / 154`)

| Tool | Count | Tool Accuracy | Exact Match | Primary Miss Pattern |
|---|---:|---:|---:|---|
| `cannot_answer` | 63 | `100.00%` | `100.00%` | None (`0` misses) |
| `ask_user` | 91 | `92.31%` | `92.31%` | `7` false moves on ambiguous/vague commands |
| `flag_dups` | 76 | `100.00%` | `69.74%` | `23` misses, **100% folder string typos** |
| `search_files` | 133 | `99.25%` | `56.39%` | `57` misses, **copy stutter/truncation** (e.g. `bulletin` -> `bulletinlletin`, `quarterly audit notes` -> `quarterlyly aud`) |
| `propose_move` | 137 | `70.80%` | `40.15%` | `40` filename spelling misses rejected by grounding + `40` truncated folder paths (e.g. `compliance/runbooks` -> `compliance/run`) + `2` both wrong |

#### Exact Error Breakdown Across All `170` Unseen Misses
| Failure Bucket | Count | Share of All Misses | Solved in Sbup v2 By |
|---|---:|---:|---|
| `search_query_mismatch` (stutter/truncation) | 57 | `33.5%` | Word-span pointer (`query_span: [start, end]`) + clean span extraction |
| `propose_move -> ask_user` (filename typo rejected) | 40 | `23.5%` | Candidate file slot ID (`file_slot: "F0".."F11"`) |
| `move_folder_spelling_wrong` | 40 | `23.5%` | Candidate folder slot ID (`folder_slot: "D0".."D7"`) |
| `flag_dups_folder_wrong` | 23 | `13.5%` | Candidate folder slot ID (`folder_slot: "D0".."D7"`) |
| `ask_user -> propose_move` (false action) | 7 | `4.1%` | Better hard negatives + `~4.2M` 4L capacity + confidence gate |
| `move_file_and_folder_wrong` | 2 | `1.2%` | Candidate slot IDs (`F0..F11`, `D0..D7`) |
| `search_files -> cannot_answer` | 1 | `0.6%` | Expanded search training diversity |
| **Total Copy/Spelling Artifacts** | **162 / 170** | **`95.3%`** | **Slot IDs + Word-Span Pointers** |

#### 60 Golden Commands (`golden_60`)
- **Overall Exact Match:** `71.67%` (`43 / 60`)
- **False Action Rate:** `0.0%` (`0 / 20`)
- **Breakdown of all `17` misses:** `8` `propose_move` filename typos turned into `ask_user(missing_file)`, `6` `search_files` query stutters/truncations, `2` `flag_dups` folder typos, `1` `propose_move` folder typo (`17 / 17 = 100%` copy/spelling artifacts).

---

## 2. Document Sorter Audit (`tiny-doc-router-scratch`, `1,773` Test Docs >=40 Alpha Chars)

### Headline Discovery: Merging 16 Archival Classes Into 8 Clear Groups Lifts Accuracy by `+5.93 pts` Before Any Retraining

#### Top Confusions in 16-Class Archival Taxonomy
1. `scientific_report -> scientific_publication` (`16`)
2. `letter -> memo` (`13`) + `memo -> letter` (`6`) = `19` mutual confusions
3. `presentation -> news_article` (`12`) + `advertisement -> news_article` (`5`)
4. `invoice -> budget` (`12`)
5. `news_article -> scientific_publication` (`10`)

#### Zero-Retrain Comparison (Summed Class Probabilities on `1,773` Unseen Docs)
| Taxonomy Mode | Accuracy | Macro-F1 | Confident (`>=0.70`) Auto-Route Acc | Review Queue Rate |
|---|---:|---:|---:|---:|
| Current 16 Archival Classes | `77.04%` | `73.40%` (full split) | `92.62%` | `38.55%` |
| **8 Clear Modern Groups (Zero Retrain)** | **`82.97%`** | **`84.32%`** | **`94.11%`** | **`30.12%`** |
| 9 Groups (Separate `notes_handwritten`) | `82.74%` | `83.38%` | `93.87%` | `30.96%` |

**Decision for Sprint 2:** Lock the **8 clear modern base categories** (`finance_receipts`, `forms_applications`, `letters_memos`, `emails_messages`, `reports_academic`, `specs_manuals`, `slides_media`, `resumes_profiles`), retrain natively on full `13,600` RVL-CDIP OCR + `DocLayNet-v1.2` + modern office documents, and pair with Sbup's `<10 s` pure-Rust personal folder trainer.
