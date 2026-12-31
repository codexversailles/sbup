# Sbup

I am building **Sbup**, a standalone offline Windows file organizer written in pure Rust.

I wanted an app that can search inside my messy folders, catch duplicate files without merging separate invoices, and move documents around safely without ever handing delete permissions to an AI or uploading my personal files to a cloud API. Every small model in the stack is trained from scratch by me on public text data (zero downloaded third-party neural weights). For scanned PDFs, images, and photo-pasted Office docs, Sbup calls Windows 11's built-in offline OS services (`Windows.Media.Ocr` and `Windows.Data.Pdf`, `0 MB` bundled weights).

No chatbot, no cloud subscription, no permanent delete button, and built to stay under `600 MB` of RAM on a regular 4-core laptop with no GPU.

## Where Sbup Is Right Now (Sprints 0 to 6 Complete)

I built Sbup in Agile sprints so every piece got tested on real folders before adding the next layer.

| Sprint | Milestone | Status |
| :--- | :--- | :--- |
| **Sprint 0** | Failure audit, v2 file/action contracts, pure-Rust 4,096-vocab tokenizer & text cleaner | **Done** (`100%` parity with Python golden vectors) |
| **Sprint 1** | Windows path firewall, hash-locked dry-run plans, one-click undo journal, fast hybrid document search, smart duplicate finder, CLI runner, 16-attack red-team suite | **Done** (`23 / 23` Rust tests, `0` warnings, `16 / 16` attacks blocked) |
| **Sprint 2 + v2.1** | 8-category modern document sorter (`20,551` public archival + modern docs) + `<10 s` pure-Rust "Teach It My Folders" trainer + `<5 ms` learning from corrections & undos | **Done** (`29 / 29` Rust tests, `88.26%` plain-text 8-type / `96.02%` confident auto-route / `95.71%` modern plain-text) |
| **Sprint 3** | WizTree-style 2-tier fast drive scan (no-admin 4-thread Win32 default + optional read-only `$MFT`/USN helper + smart auto-exclusions), hardened Office/PDF extractors, Windows built-in OCR with 2D `(x, y)` boxes & `BLAKE3` cache, zero-AI 3-to-5 sentence extractive summaries | **Done** (`39 / 39` Rust tests, `0` warnings, `58,751` files mapped in `0.998 s`, `0 MB` added OCR weights) |
| **Sprint 3.5** | Zero-body non-document auto-categorizer, atomic app/game/mod/repo bundle protection (`--top-level-only`), header-only photographer & event EXIF date sorter (`nom-exif`, RAW+JPEG+`.xmp` lockstep pairing, SQLite header cache), and seek-sampled journal fingerprinting for `>32 MB` files | **Done** (`41 / 41` Rust tests, `0` warnings, `1,467` real EXIF photos clustered in `2.63 s` warm / `75.3 MB` RAM, `31` bundles / `25,316` internal files protected) |
| **Sprint 4 + 4.5** | Pure-Rust multilingual Command Brain v2 (`2.68M` scratch 4L Slot-Pointer Decoder, `2.62 MB` INT8 `.safetensors`, byte-walk JSON FSM, English/Bisaya/Tagalog/Taglish, 12 tools) + 12 P0-P1 stress-hardening fixes (250 MB ZIP-bomb `58.5 MB` RAM, 5k dedup `0.80 s`, 5k cold scan `12.39 s`) | **Done** (`50 / 50` Rust tests, `0` warnings, `93.33%` unseen 600-cmd exact / `99.06%` `propose_move` exact, `100%` valid JSON, `24 / 24` parity) |
| **Sprint 5** | Devin-inspired chat-first desktop GUI (`crates/sbup-tauri` on `tauri 2.13.1` + `ui/` Vite/React/Tailwind v4 over `sbup-api`, zero preview mocks, non-intrusive `AppData` DB default, visual file-stack -> folder transfer cards, Session Timeline jump, live Workspace/Undo/Settings inspector) | **Done** (`sbup.exe` `15.83 MB`, `WINDOWS_GUI` subsystem, zero console window) |
| **Sprint 6** | Named-pipe IPC frame/path firewall, atomic `manifest_locks` double-apply protection, P2 edge polish (`ALL CAPS`, explicit years, tag normalization, 21-ext executable refusal), **26-attack Red-Team v2** suite, and portable Windows `v0.1.0` release packaging (`scripts/package_release.ps1`) | **Done** (`53 / 53` Rust tests, `0` warnings, `26 / 26` attacks blocked, `sbup-v0.1.0-win64-portable.zip` `22.09 MB`) |

## What Works Today

- **WizTree-style fast drive mapping (`drive-map`) & smart auto-exclusions:** Scans `58,000+` mixed files in under 1 second in default no-admin mode (4-thread native Win32 `FindFirstFileExW`) and automatically excludes OS directories, developer caches (`.git`, `node_modules`, `target`, `.venv`), and game/mod/video/audio trees so text indexing never wastes CPU on non-documents. Also includes an optional standalone read-only elevated `$MFT`/USN helper (`sbup-mft-helper.exe`) locked behind a per-user Windows SDDL Named Pipe (`PIPE_REJECT_REMOTE_CLIENTS`) with automatic fallback to no-admin mode.
- **Reads text inside Office docs, PDFs, images, and scans (`scan`, `ocr`):** Hardened native extractors read plain text, Markdown, CSV, Word (`.docx` headers, tables, footnotes, and embedded images), Excel (`.xlsx` sheet names, shared strings, inline strings, and numbers), PowerPoint (`.pptx` numerically ordered slides and speaker notes), and PDFs (including `/ToUnicode` CMap decoding). For scanned PDFs, photos, and photo-pasted Office docs, Sbup uses Windows 11's built-in offline `Windows.Data.Pdf` and `Windows.Media.Ocr` (`0 MB` added weights), caches results permanently in SQLite by `BLAKE3` hash, and passes real 2D `(x, y)` word bounding boxes straight into the document sorter.
- **Zero-AI 3-to-5 sentence file summaries (`summarize`):** Pulls the top verbatim key sentences out of any document using TF-IDF, heading overlap, fact-anchor density, and MMR redundancy filtering (zero hallucinated words, cached in SQLite in `<2 ms`).
- **Searches inside files fast (`search`):** Skips unchanged files on later scans and combines keyword search (`FTS5`) with compact vector search (`sqlite-vec` `int8`) using weighted reciprocal rank fusion.
- **Catches real duplicates without touching separate invoices:** Exact byte matches plus near-duplicate and forwarded-wrapper checks, paired with fact-anchor verification (numbers and proper nouns) so two different vendor invoices using the same company template never get merged.
- **Three-step safety lock (zero permanent delete):**
  1. Read commands only scan and search.
  2. Plan commands save a dry-run preview locked with a SHA-256 hash.
  3. Apply only runs when you pass that exact hash back, checks every file right before moving so mid-flight edits abort the whole batch, quarantines duplicates instead of deleting them, and logs every move to SQLite so one `undo` command puts every file back byte-for-byte.
- **Windows path firewall:** Blocks `..` traversal, backslashes, NTFS Alternate Data Streams (`:stream`), Windows reserved device names (`CON`, `NUL`, `COM1`), trailing dots/spaces, open Office lock files (`~$`), live NTFS directory junctions (`FILE_ATTRIBUTE_REPARSE_POINT`), and executable extensions on file open.
- **Prompt airgap & offline multilingual Command Brain (`ask`):** Understands plain English, Bisaya/Cebuano, Tagalog, and Taglish commands (`2.68M`-param `2.62 MB` INT8 scratch-trained Slot-Pointer Decoder with a byte-walk JSON state machine) across 12 safe tools (`search_files`, `propose_move`, 2-step `find_and_move`, `propose_sort`, `propose_rename`, `tag_files`, `open_file`, `summarize_file`, `propose_undo`, `flag_dups`, `ask_user`, and `cannot_answer`). Document body text, OCR text, and search snippets never enter the command prompt, candidate filenames are masked out of Pointer-Copy, and delete/wipe/panasa/burahin commands are refused immediately.
- **8-category modern document sorter (`sort`):** Sorts documents out of the box across 8 everyday groups (`Finance`, `Forms`, `Letters_and_Memos`, `Emails`, `Reports_and_School`, `Specs_and_Manuals`, `Slides_and_Media`, `Resumes`) trained from scratch on 8 public datasets (`HAMMALE/rvl_cdip_OCR`, `docling-project/DocLayNet-v1.2`, `naver-clova-ix/cord-v2`, `mychen76/invoices-and-receipts_ocr_v1`, `nielsr/funsd-layoutlmv3`, `corbt/enron-emails`, `InferencePrince555/Resume-Dataset`, and `fancyzhx/ag_news`). Strips software version strings (`v3.4.27`, `SDK 1.6.29`) and IP addresses so they never turn into fake future dates, preserves all office and image extensions, and leaves uncertain files untouched in place by default.
- **"Teach It My Folders" (`teach`) & continual learning (`feedback`):** Learns any existing personal folder layout in pure Rust in milliseconds (`<10 s` target, zero Python or cloud calls, `<2 MB` `.safetensors`). Fixing one file via `feedback` updates the local model in `<5 ms` so the next similar file goes straight to your chosen folder, and undoing a batch sort automatically lowers confidence on the reverted mapping.
- **Zero-body non-document sorter & atomic bundle guard (`sort --mode all|nondocs`, `--top-level-only`):** Sorts loose non-document files (`Archives`, `Installers`, `Audio`, `Videos`, `Design_and_3D`, `Fonts`, and opt-in `--include-code` for `Code_and_Data`) using `0` file-body reads while automatically detecting and locking extracted app, game, mod, and code repository folders (`.git`, `Cargo.toml`, `package.json`, `composer.json`, `.sln`, `.exe` + `.dll`/`.pak`) so their internal files are never moved out of place.
- **Header-only photographer & event EXIF date sorter (`sort --mode photos`, `--group-events`, `--split-raw`, `--by-camera`):** Reads EXIF `DateTimeOriginal` and MP4/MOV video track headers using pure-Rust `nom-exif` (`Read + Seek`, skipping multi-GB payloads, cached in SQLite `media_metadata`). Follows a 4-tier capture-date fallback chain (EXIF/video track -> filename timestamp -> folder date hint -> OS `mtime`), separates `Photos`, `Screenshots`, and `Saved_Images`, clusters event shoots by quiet time gap (`--event-gap-hours`, default `4`), preserves human-named albums (`Photos/YYYY/YYYY-MM-DD - <Album>/`), and keeps RAW + JPEG + `.xmp` sidecar pairs locked together even through `_2` collision suffixes.
- **Fast `192 KB` seek-sampled journal fingerprinting (`>32 MB` files):** Files `<= 32 MB` use full-file SHA-256 + BLAKE3 hashing; multi-GB videos, RAWs, and archives use a deterministic `192 KB` 3-window fingerprint (`size || head 64 KB || mid 64 KB || tail 64 KB`) with full TOCTOU verification on `plan`, `apply`, and `undo`.

## Verified Numbers (Intel i5-1155G7, 4 Cores, No GPU, Windows 11)

- **Workspace tests:** `53 / 53` passed (`0` compiler or Cargo warnings, `26 / 26` automated Red-Team v2 security attacks blocked, `24 / 24` Rust-vs-Python Brain v2 golden parity cases, `16 / 16` Rust-vs-Python golden router parity cases, atomic concurrent double-apply race guard, named-pipe IPC frame/path firewall, live `Windows.Media.Ocr` + `BLAKE3` cache, prompt-airgap, EXIF event clustering + RAW/sidecar lockstep + bundle protection, and `36 MB` off-window seek-fingerprint TOCTOU tamper detection)
- **Multilingual Command Brain v2 (`2.68M` scratch Slot-Pointer Decoder, `2.622 MB` INT8 `.safetensors`, 600 unseen commands over 662 disjoint unseen vocab words):**
  - Overall unseen exact match: `93.33%` (`98.67%` tool accuracy, `100.0%` schema-valid JSON, `best_val_loss = 0.01574`)
  - `propose_move` unseen exact match: `99.06%` (up from `40.15%` in Stage 5); `propose_sort`, `propose_undo`, `open_file`, `summarize_file`, `flag_dups`: `100.0%` each
  - Per-language unseen exact match: English `93.26%`, Bisaya/Cebuano `93.10%`, Tagalog `93.16%`, Taglish `94.12%`
  - Pure-Rust release inference (`AVX2+FMA` runtime dispatch + zero-alloc KV-cache + byte-walk FSM): `45.30 ms` median (`26.19 ms` min, `69.48 ms` max; `4.0x` faster than PyTorch `180.82 ms`), `51.7 MB` peak CLI RAM (`<600 MB` budget), `24 / 24` exact Rust-vs-Python parity
- **Red-team security checks blocked:** `26 / 26` (`100%`, including live Windows `mklink /J` junction escape, OCR & 2-step prompt airgap, 21-extension executable open block, named-pipe IPC frame/path firewall, atomic bundle guard, 250 MB DOCX ZIP-bomb cap, 36 MB off-window TOCTOU, concurrent double-apply race, and zero unapproved file moves)
- **Portable Windows release binaries (`dist/sbup-portable-win64/` / `sbup-v0.1.0-win64-portable.zip` `22.09 MB`):** `sbup.exe` (`15.83 MB`, Tauri 2 `WINDOWS_GUI` desktop app), `sbup-cli.exe` (`8.09 MB`), optional read-only `sbup-mft-helper.exe` (`0.39 MB`)
- **Large messy mixed-folder stress test (`51,879` real files / `69.06 GB`, read-only `--app-data-db`):**
  - `drive-map` (no-admin 4-thread Win32): `989.0 ms` (`57.3 MB` peak RAM)
  - Cold `scan` + `86` OCR pages: `58.86 s` (`429.1 MB` peak RAM, `61.8 MB` SQLite DB); warm re-scan `2.21 s` (`75.8 MB` peak RAM)
  - `sort --mode photos --group-events --keep-names`: `1,467` loose EXIF photos/media clustered (`9.34 s` cold / `74.4 MB` peak RAM, `2.63 s` warm / `75.3 MB` peak RAM), `31` app/project/mod bundles (`25,316` internal files) kept intact
  - `sort --mode all --top-level-only --keep-names`: `3.65 s` (`98.2 MB` peak RAM, `147` loose top-level files checked, `30/30` non-docs and `67/68` top-level images accurate)
  - `sort --mode all --group-events --keep-names`: `5.09 s` (`98.7 MB` peak RAM, `2,073` loose files checked, `31` bundles / `25,316` internal files kept intact)
- **WizTree-style Tier-1 drive scan (real mixed folder, `58,751` files / `42.12 GB`, no-admin Win32):**
  - Warm Tier-1 scan: `998.27 ms` (`0.998 s`; cold `3.75 s`)
  - Auto-excluded before text indexing: `32,103` files (`9.96 GB` of video, audio, game/mod, and dev cache trees skipped)
- **Offline built-in Windows OCR (`Windows.Media.Ocr` + `Windows.Data.Pdf`, `0 MB` added weights):**
  - Fresh scanned PDF page render + OCR + 224 `(x, y)` word boxes: `319.90 ms`
  - Cached repeat lookup by `BLAKE3` hash: `2.07 ms`
- **Zero-AI extractive summary (`summarize`):** `14.74 ms` fresh on a full multi-chapter PDF, `1.90 ms` cached
- **Modern 8-Type Base Sorter (`3,126` held-out public docs, tested plain-text-only with zero 2D-box shortcut):**
  - Overall plain-text 8-type accuracy: `88.26%` (`88.56%` Macro-F1, `0.0150` ECE; boxed `87.94%`)
  - Confident auto-route precision (`>= 0.70`): `96.02%` (`19.64%` review rate)
  - Modern digital plain-text slice (`DocLayNet`, `CORD-v2`, `FUNSD`, `Enron`, `Resumes`, `AG News`): `95.71%` accuracy (`99.03%` confident auto-route)
  - Archival 1990s OCR slice (`RVL-CDIP`): `82.57%` accuracy (`93.08%` confident auto-route)
  - Personal folder open-set engine (`DOC` 1-vs-rest sigmoids + `ADB` per-folder spherical radii + local drive IDF): `75.35 ms` local training (`451.6 KB` `.safetensors`), `0` false personal-folder captures on loose files
- **400-file release benchmark (`sbup-cli bench --files 400`):**
  - Cold scan + index: `232.48 ms`
  - Warm re-scan (`0` changed files): `12.51 ms` (`18.6x` faster)
  - Hybrid search median latency: `1.62 ms`
  - Apply + 1-click undo (`100%` SHA-256 parity): `23.79 ms` / `14.11 ms`
  - SQLite index size: `1,060 KB`

## Quick Start (Desktop App, Portable Bundle & CLI)

Build and package the portable Windows bundle (creates `dist\sbup-portable-win64\sbup.exe`, `sbup-cli.exe`, `sbup-mft-helper.exe`, `models\`, and `SHA256SUMS.txt`):

```powershell
cargo test --workspace
powershell -ExecutionPolicy Bypass -File scripts\package_release.ps1
.\dist\sbup-portable-win64\sbup.exe
```

Run the self-contained 400-file throwaway benchmark (cleans up its own temp folder):

```powershell
.\target\release\sbup-cli.exe bench --files 400
```

Run read-only drive mapping, scanning, OCR inspection, summaries, search, sorting, and duplicate checks on a folder (adding `--app-data-db` keeps the SQLite index under `%LOCALAPPDATA%\Sbup\indexes\` so no hidden folders are placed inside your directory):

```powershell
.\target\release\sbup-cli.exe ask --root "C:\path\to\folder" --command "pangitaa ang acceptance letter" --app-data-db
.\target\release\sbup-cli.exe ask --root "C:\path\to\folder" --command "sort my photos by event and split raw" --app-data-db
.\target\release\sbup-cli.exe ask --root "C:\path\to\folder" --command "find my invoices pdf and move them to Finance" --app-data-db
.\target\release\sbup-cli.exe ask --root "C:\path\to\folder" --command "burahin mo yung report.pdf" --app-data-db
.\target\release\sbup-cli.exe drive-map --root "C:\path\to\folder" --top 15 --app-data-db
.\target\release\sbup-cli.exe scan --root "C:\path\to\folder" --app-data-db
.\target\release\sbup-cli.exe search --root "C:\path\to\folder" --query "invoice" --top-k 5 --app-data-db
.\target\release\sbup-cli.exe summarize --root "C:\path\to\folder" --file "report.pdf" --sentences 4 --app-data-db
.\target\release\sbup-cli.exe ocr --root "C:\path\to\folder" --file "scan.pdf" --app-data-db
.\target\release\sbup-cli.exe dedup --root "C:\path\to\folder" --app-data-db
.\target\release\sbup-cli.exe sort --root "C:\path\to\folder" --mode all --top-level-only --keep-names --app-data-db
.\target\release\sbup-cli.exe sort --root "C:\path\to\folder" --mode photos --group-events --split-raw --keep-names --app-data-db
.\target\release\sbup-cli.exe sort --root "C:\path\to\folder" --mode docs --keep-names --app-data-db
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
- `crates/sbup-ntfs`: Windows NTFS path firewall, junction/reparse guard, atomic app/game/repo bundle detector, `192 KB` seek-sampled large-file fingerprinter, 4-thread native Win32 `FindFirstFileExW` Tier-1 scanner, smart OS/dev/media auto-exclusions, `notify 9.0.1` folder watcher, and optional `$MFT`/USN Named-Pipe client.
- `crates/sbup-mft-helper`: Optional standalone read-only elevated `$MFT`/USN Change Journal helper binary locked with a per-user Windows SDDL Named Pipe (`PIPE_REJECT_REMOTE_CLIENTS`).
- `crates/sbup-extract`: Hardened zero-handle-leak text, OpenXML (`.docx`/`.xlsx`/`.pptx`), and `/ToUnicode` PDF extractors, pure-Rust `nom-exif` header-only photo/video metadata reader, Windows 11 built-in `Windows.Media.Ocr` + `Windows.Data.Pdf` provider (`0 MB` weights), zero-AI extractive summarizer, and heading-aware chunker.
- `crates/sbup-journal`: Content-hashed dry-run manifests (`MOVE`, `RENAME`, `QUARANTINE`, `TAG`), pre-flight TOCTOU verification (full hash `<= 32 MB`, `192 KB` seek-sampled hash `> 32 MB`), and SQLite undo journal (`rusqlite 0.44.0`).
- `crates/sbup-index`: SQLite WAL + `drive_volumes` + `ocr_cache` (`BLAKE3`) + `media_metadata` + `summary_cache` + FTS5 + dynamic `sqlite-vec 0.1.9` (`vec_int8`) hybrid search and pure-Rust MinHash LSH + SpotSigs duplicate detector.
- `crates/sbup-router`: Pure-Rust modern 8-type document sorter (`safetensors` 14-subhead-to-8-base NB-SVM/SVC/LR + 88d spatial features fed by live OCR boxes), zero-body non-doc metadata sorter, photographer & event EXIF date clusterer with RAW+JPEG+`.xmp` lockstep disambiguation, `vX.Y.Z`-safe date extractor, `<10 s` open-set `DOC`+`ADB` personal folder trainer, and `<5 ms` SQLite `routing_feedback` continual learner.
- `crates/sbup-engine` & `crates/sbup-cli`: Airgapped engine coordinator, terminal runner (`ask`, `scan`, `drive-map`, `search`, `summarize`, `ocr`, `dedup`, `teach`, `sort`, `feedback`, `plan-move`, `apply`, `undo`, `journal`, `bench`), and red-team + Sprint 2 + Sprint 3 + Sprint 3.5 + Sprint 4 integration test suites.
- `crates/sbup-brain`: Pure-Rust Command Brain v2 (`candle-core 0.11.1` tensor validation + runtime-dispatched AVX2+FMA KV-cache Slot-Pointer Decoder, byte-walk BPE JSON FSM, symbolic `when` date expansion, and strict prompt airgap).

## License

MIT
