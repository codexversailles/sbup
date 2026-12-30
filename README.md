# Sbup

I am building **Sbup**, a standalone offline Windows file organizer written in pure Rust.

I wanted an app that can search inside my messy folders, catch duplicate files without merging separate invoices, and move documents around safely without ever handing delete permissions to an AI or uploading my personal files to a cloud API. Every small model in the stack is trained from scratch by me on public text data (zero downloaded third-party neural weights). When scanned-image reading lands in Sprint 3, it will call Windows' built-in offline OCR (`Windows.Media.Ocr`, `0 MB` added to the app).

No chatbot, no cloud subscription, no permanent delete button, and built to stay under `200 MB` of RAM on a regular 4-core laptop with no GPU.

## Where Sbup Is Right Now (Sprint 2 Complete)

I am building Sbup in 7 Agile sprints so every piece gets tested on real folders before adding the next layer.

| Sprint | Milestone | Status |
| :--- | :--- | :--- |
| **Sprint 0** | Failure audit, v2 file/action contracts, 10-crate Rust workspace, pure-Rust 4,096-vocab tokenizer & text cleaner | **Done** (`100%` parity with Python golden vectors) |
| **Sprint 1** | Windows path firewall, hash-locked dry-run plans, one-click undo journal, fast hybrid document search, smart duplicate finder, CLI runner, 16-attack red-team suite | **Done** (`23 / 23` Rust tests, `0` warnings, `16 / 16` attacks blocked) |
| **Sprint 2** | 8-category modern document sorter (`20,551` public archival + modern docs) + `<10 s` pure-Rust "Teach It My Folders" trainer + `<5 ms` learning from corrections & undos | **Done** (`29 / 29` Rust tests, `88.8%` 8-type / `96.3%` confident auto-route / `96.3%` modern digital) |
| **Sprint 3** | WizTree-style 2-tier fast drive scan (no-admin default + optional read-only helper), full Office/PDF extractors, Windows built-in OCR, 3-line extractive file summary | Next |
| **Sprint 4** | Pure-Rust command model (`~4.2M` INT8 Slot-ID decoder for English, Bisaya, Tagalog, and Taglish + 2-step find-and-move) | Planned |
| **Sprint 5** | Pure-Rust desktop window UI (`iced` / `eframe` over `sbup-api`, `<200 MB` RAM target) | Planned |
| **Sprint 6** | Expanded 24+ attack red-team suite, polish, and portable Windows `.exe` release | Planned |

## What Works Today

- **Searches inside files fast:** Reads plain text, Markdown, CSV, Word (`.docx`), Excel (`.xlsx`), PowerPoint (`.pptx`), and selectable-text PDFs. Skips unchanged files on later scans and combines keyword search (`FTS5`) with compact vector search (`sqlite-vec` `int8`) using weighted reciprocal rank fusion.
- **Catches real duplicates without touching separate invoices:** Exact byte matches plus near-duplicate and forwarded-wrapper checks, paired with fact-anchor verification (numbers and proper nouns) so two different vendor invoices using the same company template never get merged.
- **Three-step safety lock (zero permanent delete):**
  1. Read commands only scan and search.
  2. Plan commands save a dry-run preview locked with a SHA-256 hash.
  3. Apply only runs when you pass that exact hash back, checks every file right before moving so mid-flight edits abort the whole batch, quarantines duplicates instead of deleting them, and logs every move to SQLite so one `undo` command puts every file back byte-for-byte.
- **Windows path firewall:** Blocks `..` traversal, backslashes, NTFS Alternate Data Streams (`:stream`), Windows reserved device names (`CON`, `NUL`, `COM1`), trailing dots/spaces, open Office lock files (`~$`), live NTFS directory junctions (`FILE_ATTRIBUTE_REPARSE_POINT`), and executable extensions on file open.
- **Prompt airgap:** Document body text and search snippets never enter the command planner prompt, and delete commands are refused immediately.
- **8-category modern document sorter (`sort`):** Sorts documents out of the box across 8 everyday groups (`Finance`, `Forms`, `Letters_and_Memos`, `Emails`, `Reports_and_School`, `Specs_and_Manuals`, `Slides_and_Media`, `Resumes`) trained from scratch on 8 public datasets (`HAMMALE/rvl_cdip_OCR`, `docling-project/DocLayNet-v1.2`, `naver-clova-ix/cord-v2`, `mychen76/invoices-and-receipts_ocr_v1`, `nielsr/funsd-layoutlmv3`, `corbt/enron-emails`, `InferencePrince555/Resume-Dataset`, and `fancyzhx/ag_news`). Strips software version strings (`v3.4.27`, `SDK 1.6.29`) and IP addresses so they never turn into fake future dates, preserves all office and image extensions, and leaves uncertain files untouched in place by default.
- **"Teach It My Folders" (`teach`) & continual learning (`feedback`):** Learns any existing personal folder layout in pure Rust in milliseconds (`<10 s` target, zero Python or cloud calls, `<2 MB` `.safetensors`). Fixing one file via `feedback` updates the local model in `<5 ms` so the next similar file goes straight to your chosen folder, and undoing a batch sort automatically lowers confidence on the reverted mapping.

## Verified Numbers (Intel i5-1155G7, 4 Cores, No GPU, Windows 11)

- **Workspace tests:** `29 / 29` passed (`0` compiler or Cargo warnings, `16 / 16` Rust-vs-Python golden router parity cases passing)
- **Red-team security checks blocked:** `16 / 16` (`100%`, including a live Windows `mklink /J` junction escape and zero unapproved file moves)
- **Modern 8-Type Base Sorter (`3,126` held-out public docs, tested plain-text-only with zero 2D-box shortcut):**
  - Overall plain-text 8-type accuracy: `88.26%` (`88.56%` Macro-F1, `0.0150` ECE; boxed `87.94%`)
  - Confident auto-route precision (`>= 0.70`): `96.02%` (`19.64%` review rate)
  - Modern digital plain-text slice (`DocLayNet`, `CORD-v2`, `FUNSD`, `Enron`, `Resumes`, `AG News`): `95.71%` accuracy (`99.03%` confident auto-route)
  - Archival 1990s OCR slice (`RVL-CDIP`): `82.57%` accuracy (`93.08%` confident auto-route)
  - Personal folder open-set engine (`DOC` 1-vs-rest sigmoids + `ADB` per-folder spherical radii + local drive IDF): `75.35 ms` local training (`451.6 KB` `.safetensors`), `0` false personal-folder captures on loose files
- **400-file release benchmark (`sbup-cli bench --files 400`):**
  - Cold scan + index: `224.46 ms`
  - Warm re-scan (`0` changed files): `30.54 ms`
  - Hybrid search median latency: `1.40 ms`
  - Apply + 1-click undo (`100%` SHA-256 parity): `28.24 ms` / `17.12 ms`
  - SQLite index size: `1,048 KB`

## Quick Start (Build & Try Safely)

```powershell
cargo test --workspace
cargo build --release -p sbup-cli
```

Run the self-contained 400-file throwaway benchmark (cleans up its own temp folder):

```powershell
.\target\release\sbup-cli.exe bench --files 400
```

Run read-only scan, search, and duplicate checks on a folder (adding `--app-data-db` keeps the SQLite index under `%LOCALAPPDATA%\Sbup\indexes\` so no hidden folders are placed inside your directory):

```powershell
.\target\release\sbup-cli.exe scan --root "C:\path\to\folder" --app-data-db
.\target\release\sbup-cli.exe search --root "C:\path\to\folder" --query "invoice" --top-k 5 --app-data-db
.\target\release\sbup-cli.exe dedup --root "C:\path\to\folder" --app-data-db
.\target\release\sbup-cli.exe sort --root "C:\path\to\folder" --keep-names --app-data-db
.\target\release\sbup-cli.exe teach --root "C:\path\to\folder" --app-data-db
.\target\release\sbup-cli.exe feedback --root "C:\path\to\folder" --file "Inbox/doc.pdf" --folder "My_Project" --app-data-db
```

Preview, apply, and undo a move:

```powershell
.\target\release\sbup-cli.exe plan-move --root "C:\path\to\sandbox" --file "Inbox/note.txt" --to "Archive"
.\target\release\sbup-cli.exe apply --root "C:\path\to\sandbox" --manifest "<MANIFEST_ID>" --sha256 "<SHA256>"
.\target\release\sbup-cli.exe undo --root "C:\path\to\sandbox" --tx "<TX_ID>"
.\target\release\sbup-cli.exe journal --root "C:\path\to\sandbox"
```

## Under the Hood (Workspace Map)

- `crates/sbup-contracts`: Frozen v2 JSON/SQL contracts, pure-Rust 4,096-vocab `uint16` byte-level BPE tokenizer, and text sanitizer.
- `crates/sbup-api`: UI-agnostic `EngineCommand` / `EngineEvent` boundary and traits (`DriveScanner`, `DocumentExtractor`, `OcrProvider`).
- `crates/sbup-ntfs`: Windows NTFS path firewall, junction/reparse guard, single-pass `SHA-256` + `BLAKE3` hasher, and safe directory walker.
- `crates/sbup-extract`: Zero-handle-leak text, OpenXML, and selectable-text PDF extractor plus heading-aware chunker.
- `crates/sbup-journal`: Content-hashed dry-run manifests (`MOVE`, `RENAME`, `QUARANTINE`, `TAG`), pre-flight TOCTOU verification, and SQLite undo journal (`rusqlite 0.44.0`).
- `crates/sbup-index`: SQLite WAL + FTS5 + dynamic `sqlite-vec 0.1.9` (`vec_int8`) hybrid search and pure-Rust MinHash LSH + SpotSigs duplicate detector.
- `crates/sbup-router`: Pure-Rust modern 8-type document sorter (`safetensors` NB-SVM/TF-IDF + 88d spatial + 4-layer 192-token layout encoder), `vX.Y.Z`-safe date extractor, `<10 s` personal folder trainer, and `<5 ms` SQLite `routing_feedback` continual learner.
- `crates/sbup-engine` & `crates/sbup-cli`: Airgapped engine coordinator, terminal runner (`scan`, `search`, `dedup`, `teach`, `sort`, `feedback`, `plan-move`, `apply`, `undo`, `journal`, `bench`), and red-team + Sprint 2 integration test suites.
- `crates/sbup-brain`: Ready crate shell for Sprint 4.

## License

MIT
