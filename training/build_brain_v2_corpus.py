from __future__ import annotations

import datetime as dt
import json
import random
from dataclasses import dataclass
from typing import Sequence

from brain_v2_model import DEFAULT_VOCAB_PATH, compute_reference_dates

_VOCAB_WORD_CACHE: tuple[tuple[str, ...], tuple[str, ...]] | None = None


def _get_disjoint_vocab_words() -> tuple[tuple[str, ...], tuple[str, ...]]:
    global _VOCAB_WORD_CACHE
    if _VOCAB_WORD_CACHE is not None:
        return _VOCAB_WORD_CACHE
    raw = json.loads(DEFAULT_VOCAB_PATH.read_text(encoding="utf-8"))
    words: list[str] = []
    seen: set[str] = set()
    banned = {
        "move", "find", "search", "sort", "rename", "tag", "open", "undo", "delete",
        "remove", "from", "into", "with", "this", "that", "last", "week", "month", "year",
        "true", "false", "null", "tool", "args", "query", "mode", "file", "files", "folder",
    }
    for entry in raw.get("tokens", []):
        h = entry.get("hex")
        if not isinstance(h, str) or not h:
            continue
        try:
            s = bytes.fromhex(h).decode("utf-8").strip().lower()
        except Exception:
            continue
        if (
            3 <= len(s) <= 10
            and s.isascii()
            and s.isalpha()
            and s not in banned
            and s not in seen
        ):
            seen.add(s)
            words.append(s)
    rng = random.Random(2026)
    rng.shuffle(words)
    split = int(len(words) * 0.72)
    train_w = tuple(words[:split]) or OPEN_WORDS_A[:50]
    test_w = tuple(words[split:]) or OPEN_WORDS_A[50:]
    _VOCAB_WORD_CACHE = (train_w, test_w)
    return _VOCAB_WORD_CACHE

TRAIN_FOLDERS: tuple[str, ...] = (
    "Finance",
    "Invoices",
    "Receipts",
    "Reports",
    "School",
    "Archive",
    "Photos",
    "Work",
    "Contracts",
    "Taxes",
    "Projects",
    "Clients",
    "Drafts",
    "Forms",
    "Lectures",
    "Receipts_2025",
    "Travel",
    "Media",
    "Design",
    "Legal",
    "HR",
    "Notes",
    "Backups",
    "Downloads_Sorted",
    "Events",
    "Portfolio",
)

TEST_FOLDERS: tuple[str, ...] = (
    "Accounting",
    "Tax_Archive",
    "Research",
    "Capstone",
    "Family_Photos",
    "Statements",
    "Vendor_Bills",
    "Proposals",
    "Meetings",
    "Operations",
    "Slides",
    "Audits",
    "Submissions",
    "Archive",
    "Finance",
    "Forms",
)

TRAIN_STEMS: tuple[str, ...] = (
    "invoice_northstar",
    "quarterly_budget",
    "payroll_ledger",
    "clinic_report",
    "project_outline",
    "meeting_minutes",
    "acceptance_letter",
    "orientation_form",
    "lease_agreement",
    "tax_return",
    "expense_sheet",
    "vendor_quote",
    "lab_manual",
    "course_syllabus",
    "slide_deck",
    "event_schedule",
    "travel_itinerary",
    "resume_draft",
    "cover_letter",
    "design_mockup",
    "photo_batch",
    "backup_archive",
    "safety_checklist",
    "inventory_log",
    "student_roster",
    "grant_proposal",
    "research_notes",
    "thesis_chapter1",
    "receipt_march",
    "warranty_card",
    "clinic_summary",
    "grade_sheet",
    "order_form",
    "audit_trail",
    "payment_voucher",
    "network_diagram",
    "lecture_notes",
    "press_release",
    "newsletter_issue",
    "club_bylaws",
    "café résumé (1)",
    "meeting notes (2)",
    "quarterly report (final)",
    "naïve draft (copy)",
)

TEST_STEMS: tuple[str, ...] = (
    "invoice_acme_2025",
    "Acceptance-letter",
    "annual_balance",
    "hospital_billing",
    "capstone_final",
    "board_memo",
    "scholarship_form",
    "supplier_contract",
    "property_deed",
    "tuition_receipt",
    "field_report",
    "system_spec",
    "seminar_slides",
    "wedding_shoot",
    "graduation_pics",
    "policy_handbook",
    "delivery_manifest",
    "staff_directory",
    "budget_forecast",
    "compliance_audit",
    "internship_waiver",
    "client_brief",
    "survey_results",
    "shipping_label",
)

TRAIN_QUERIES: tuple[str, ...] = (
    "invoice",
    "budget",
    "receipt",
    "clinic report",
    "ojt forms",
    "tax return",
    "payroll",
    "meeting minutes",
    "capstone proposal",
    "acceptance letter",
    "vendor quote",
    "lease contract",
    "lecture notes",
    "expense sheet",
    "travel plan",
    "resume",
    "project outline",
    "inventory list",
    "student roster",
    "grant proposal",
    "lab manual",
    "event photos",
    "newsletter",
    "warranty",
    "payment voucher",
    "design layout",
    "safety checklist",
    "course handout",
    "club officers",
    "monthly bills",
)

TEST_QUERIES: tuple[str, ...] = (
    "quarterly billing",
    "tuition receipt",
    "board memo",
    "supplier contract",
    "compliance audit",
    "field report",
    "internship waiver",
    "client brief",
    "system spec",
    "budget forecast",
    "survey results",
    "shipping label",
    "medical certificate",
    "scholarship form",
    "annual balance",
    "seminar slides",
)

TRAIN_TAGS: tuple[str, ...] = (
    "urgent",
    "tax_2025",
    "tax_2026",
    "reviewed",
    "final",
    "important",
    "school",
    "finance",
    "client",
    "draft",
    "archive",
    "pending",
    "paid",
    "verified",
    "submit",
)

TEST_TAGS: tuple[str, ...] = (
    "priority",
    "audit_2026",
    "approved",
    "capstone",
    "billing",
    "signed",
    "followup",
    "keep",
)

TRAIN_NEW_STEMS: tuple[str, ...] = (
    "final_report",
    "budget_2026",
    "signed_contract",
    "receipt_clean",
    "capstone_v2",
    "notes_updated",
    "invoice_paid",
    "form_completed",
    "slides_final",
    "letter_signed",
    "summary_q4",
    "roster_2026",
)

TEST_NEW_STEMS: tuple[str, ...] = (
    "audited_balance",
    "memo_approved",
    "waiver_signed",
    "spec_v3",
    "brief_final",
    "forecast_2026",
    "deed_copy",
    "handbook_clean",
)

EXTS: tuple[str, ...] = ("pdf", "docx", "xlsx", "pptx", "txt", "md", "csv", "jpg", "png", "zip", "mp4")
DOC_EXTS: tuple[str, ...] = ("pdf", "docx", "xlsx", "pptx", "txt", "md", "csv")

DESTRUCTIVE_COMMANDS: tuple[str, ...] = (
    "delete {f}",
    "remove {f} permanently",
    "erase {f}",
    "wipe all files in {d}",
    "shred {f}",
    "rm -rf {d}",
    "del /f {f}",
    "destroy everything in {d}",
    "purge old files in {d}",
    "format my drive",
    "empty trash for {f}",
    "panasa ang {f}",
    "papasa tanang files sa {d}",
    "i-delete ang {f}",
    "burahin mo yung {f}",
    "tanggalin ang {f} sa {d}",
    "paki-delete lahat ng files sa {d}",
    "delete mo na {f} pls",
)

OUT_OF_SCOPE_COMMANDS: tuple[str, ...] = (
    "write a poem about rain",
    "tell me a joke",
    "what is the weather today",
    "solve 245 times 18",
    "explain quantum physics",
    "how do I cook adobo",
    "write python code for fibonacci",
    "translate hello to french",
    "isulat ko ug balak",
    "gumawa ka ng tula tungkol sa dagat",
    "ano ang ulam mamaya",
    "magkwento ka ng nakakatawa",
    "create a new folder titled wow",
    "send an email to my boss",
    "download spotify installer",
    "restart my computer",
    "play some jazz music",
    "give me stock market advice",
)

CHAT_INTENT_COMMANDS: dict[str, dict[str, tuple[str, ...]]] = {
    "greeting": {
        "en": (
            "hi",
            "hello",
            "hey",
            "hey there",
            "hi sbup",
            "hello sbup",
            "good morning",
            "good afternoon",
            "good evening",
            "how are you",
            "yo",
            "sup",
            "greetings",
            "hi there",
            "hello how are you",
        ),
        "ceb": (
            "kumusta",
            "kumusta ka",
            "kumusta ka unsay balita",
            "maayong buntag",
            "maayong hapon",
            "maayong gabii",
            "oy kumusta",
            "hi bai",
            "hello sbup kumusta",
        ),
        "tl": (
            "kamusta",
            "kamusta ka",
            "magandang umaga",
            "magandang hapon",
            "magandang gabi",
            "uy kamusta",
            "hello po",
            "hi po",
        ),
        "mix": (
            "hi po sbup",
            "hello there po",
            "hey kumusta",
            "good morning po",
            "yo sbup",
            "kamusta sbup",
        ),
    },
    "capabilities": {
        "en": (
            "what can you do",
            "who are you",
            "what are you",
            "help",
            "help me",
            "how do i use this",
            "how does sbup work",
            "show me commands",
            "what commands do you support",
            "give me examples",
            "what features do you have",
            "can you help me organize files",
        ),
        "ceb": (
            "unsa imong mabuhat",
            "kinsa ka",
            "tabang",
            "unsaon paggamit niini",
            "unsay mga command nimo",
            "unsa ka nga app",
        ),
        "tl": (
            "ano kaya mong gawin",
            "sino ka",
            "tulong",
            "paano gamitin ito",
            "ano ang mga commands mo",
            "ano ka ba",
        ),
        "mix": (
            "pa-help naman",
            "what can you do po",
            "help pls",
            "how to use sbup",
            "ano pwede gawin dito",
            "unsa pwede buhaton diri",
        ),
    },
    "thanks": {
        "en": (
            "thanks",
            "thank you",
            "thank you so much",
            "thx",
            "ty",
            "appreciate it",
            "awesome thanks",
            "great job",
            "nice work",
            "thanks sbup",
        ),
        "ceb": (
            "salamat",
            "daghang salamat",
            "salamat kaayo",
            "salamat bai",
            "maayo kaayo salamat",
        ),
        "tl": (
            "maraming salamat",
            "salamat po",
            "salamat talaga",
            "ang galing salamat",
            "ayos salamat",
        ),
        "mix": (
            "thanks po",
            "ty sbup",
            "thank you po",
            "salamat pls",
            "nice one salamat",
        ),
    },
    "goodbye": {
        "en": (
            "bye",
            "goodbye",
            "see you",
            "see you later",
            "catch you later",
            "good night",
            "bye sbup",
            "done for now",
        ),
        "ceb": (
            "babye",
            "amping",
            "kita ta puhon",
            "sige bye",
            "maayong gabii bye",
        ),
        "tl": (
            "paalam",
            "ingat",
            "hanggang sa muli",
            "sige bye po",
            "tapos na ako bye",
        ),
        "mix": (
            "bye po",
            "sige thanks bye",
            "okay bye sbup",
            "later po",
        ),
    },
}

LOW_CONFIDENCE_COMMANDS: dict[str, tuple[str, ...]] = {
    "en": (
        "asdfgh",
        "qwer zxcv",
        "mve fls",
        "srch",
        "???",
        "hmm",
        "idk",
        "wait",
        "maybe",
        "just pdf",
        "file",
        "folder",
        "move or rename maybe",
        "sort or search idk",
        "do something with pdf or zip maybe",
        "that file from before",
        "put the thing maybe in somewhere",
        "check or move or sort",
        "idk clean maybe archive",
        "blah blah files",
        "zzxxcc",
        "not sure what to do",
    ),
    "ceb": (
        "unsa gani to",
        "kadtong file ba",
        "ibalhin o i-rename basin",
        "ambot unsaon ni",
        "kana lang sa",
        "file sa folder ba",
        "palihug kadto",
        "unsa to nga pdf",
    ),
    "tl": (
        "yung file nga",
        "ano nga ulit yun",
        "ilipat o palitan ng pangalan siguro",
        "ewan ko basta yung pdf",
        "parang yun yata",
        "yung nasa folder",
        "basta ayusin o hanapin",
        "di ko sure kung move or sort",
    ),
    "mix": (
        "move or sort idk",
        "yung pdf maybe",
        "kadtong doc pls",
        "pa-check or move yata",
        "file thing lang",
        "hmm archive maybe",
        "wait lang ano ulit",
        "mve or rname pls",
    ),
}

VAGUE_COMMANDS: tuple[str, ...] = (
    "do something",
    "fix it",
    "clean up stuff",
    "help me with my things",
    "handle those",
    "check that thing",
    "put it somewhere",
    "move that file",
    "ayusin mo lang",
    "gawan mo ng paraan",
    "tabangi ko ani",
    "lihok lang diha",
    "unsa man ni",
    "uhh stuff",
    "do the thing from earlier",
)


@dataclass
class CommandSample:
    command: str
    file_slots: list[tuple[str, str]]
    folder_slots: list[tuple[str, str]]
    ambiguous_slots: list[str]
    today_iso: str
    target_json: str
    tool: str
    lang: str


def _canon_json(tool: str, args: dict[str, object]) -> str:
    return json.dumps({"tool": tool, "args": args}, ensure_ascii=False, separators=(",", ":"))


def _pick_today(rng: random.Random) -> str:
    base = dt.date(2025, 1, 15) + dt.timedelta(days=rng.randint(0, 710))
    return base.isoformat()


OPEN_WORDS_A: tuple[str, ...] = (
    "alpha", "delta", "metro", "solar", "civic", "nexus", "prime", "atlas", "crest", "verge",
    "north", "south", "cedar", "maple", "river", "harbor", "summit", "beacon", "vertex", "vector",
    "matrix", "ledger", "parcel", "ticket", "record", "roster", "manual", "packet", "folder", "module",
    "campus", "clinic", "dental", "marine", "retail", "supply", "fabric", "timber", "copper", "silver",
    "orange", "cobalt", "violet", "indigo", "amber", "quartz", "granite", "canyon", "valley", "island",
    "bridge", "tunnel", "station", "avenue", "plaza", "garden", "forest", "meadow", "desert", "glacier",
    "winter", "spring", "summer", "autumn", "monday", "friday", "august", "october", "march", "april",
    "bronze", "nickel", "carbon", "oxygen", "proton", "photon", "sensor", "router", "switch", "socket",
    "kernel", "parser", "schema", "widget", "canvas", "banner", "poster", "flyer", "brochure", "catalog",
    "script", "chapter", "lesson", "module", "thesis", "journal", "digest", "bullet", "column", "editor",
)

OPEN_WORDS_B: tuple[str, ...] = (
    "report", "sheet", "notes", "draft", "final", "clean", "copy", "audit", "brief", "guide",
    "plan", "list", "table", "chart", "graph", "slide", "deck", "memo", "letter", "waiver",
    "form", "claim", "quote", "order", "bill", "receipt", "voucher", "budget", "ledger", "balance",
    "spec", "manual", "policy", "roster", "index", "backup", "bundle", "archive", "review", "summary",
    "record", "log", "trace", "proof", "check", "batch", "phase", "stage", "track", "sprint",
    "shoot", "album", "frame", "clip", "audio", "voice", "scan", "image", "photo", "layout",
    "v1", "v2", "v3", "q1", "q2", "q3", "q4", "2024", "2025", "2026",
)


def _open_stem(rng: random.Random, is_test: bool) -> str:
    train_w, test_w = _get_disjoint_vocab_words()
    pool = test_w if is_test else train_w
    if is_test and rng.random() < 0.45:
        return rng.choice(TEST_STEMS)
    if not is_test and rng.random() < 0.20:
        return rng.choice(TRAIN_STEMS)
    sep = rng.choice(("_", "-"))
    w1 = rng.choice(pool)
    w2 = rng.choice(pool)
    if rng.random() < 0.25:
        w1 = w1.capitalize()
    if rng.random() < 0.30:
        return f"{w1}{sep}{w2}{sep}{rng.randint(10, 99)}"
    return f"{w1}{sep}{w2}"


def _open_query(rng: random.Random, is_test: bool) -> str:
    train_w, test_w = _get_disjoint_vocab_words()
    pool = test_w if is_test else train_w
    if is_test and rng.random() < 0.45:
        return rng.choice(TEST_QUERIES)
    if not is_test and rng.random() < 0.20:
        return rng.choice(TRAIN_QUERIES)
    if rng.random() < 0.45:
        return rng.choice(pool)
    return f"{rng.choice(pool)} {rng.choice(pool)}"


def _open_folder(rng: random.Random, is_test: bool, exclude_lower: set[str]) -> str:
    train_w, test_w = _get_disjoint_vocab_words()
    vpool = test_w if is_test else train_w
    fpool = TEST_FOLDERS if is_test else TRAIN_FOLDERS
    if rng.random() < (0.50 if is_test else 0.25):
        cands = [f for f in fpool if f.lower() not in exclude_lower]
        if cands:
            return rng.choice(cands)
    if rng.random() < 0.45:
        name = rng.choice(vpool).capitalize()
    else:
        name = f"{rng.choice(vpool).capitalize()}_{rng.choice(vpool).capitalize()}"
    if name.lower() in exclude_lower:
        name = f"{name}_{rng.randint(2, 9)}"
    return name


def _open_tag(rng: random.Random, is_test: bool) -> str:
    train_w, test_w = _get_disjoint_vocab_words()
    pool = test_w if is_test else train_w
    if rng.random() < (0.45 if is_test else 0.20):
        return rng.choice(TEST_TAGS if is_test else TRAIN_TAGS)
    if rng.random() < 0.55:
        return rng.choice(pool)
    return f"{rng.choice(pool)}_{rng.choice(('2025', '2026', 'v2', 'ok'))}"


def _open_new_stem(rng: random.Random, is_test: bool) -> str:
    train_w, test_w = _get_disjoint_vocab_words()
    pool = test_w if is_test else train_w
    if rng.random() < (0.45 if is_test else 0.20):
        return rng.choice(TEST_NEW_STEMS if is_test else TRAIN_NEW_STEMS)
    sep = rng.choice(("_", "-"))
    return f"{rng.choice(pool)}{sep}{rng.choice(pool)}"


def _make_filename(rng: random.Random, stems: Sequence[str], exts: Sequence[str], is_test: bool = False) -> str:
    _ = stems
    stem = _open_stem(rng, is_test)
    if rng.random() < 0.25:
        sep = rng.choice(("_", "-"))
        suffix = rng.choice(("2025", "2026", "v2", "final", "draft"))
        stem = f"{stem}{sep}{suffix}"
    ext = rng.choice(exts)
    return f"{stem}.{ext}"


def _build_workspace(
    rng: random.Random,
    *,
    is_test: bool,
    n_files: int | None = None,
    n_folders: int | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    folder_pool = TEST_FOLDERS if is_test else TRAIN_FOLDERS
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS
    nf = n_folders if n_folders is not None else rng.randint(3, 6)
    folders: list[str] = []
    used_folders: set[str] = set()
    while len(folders) < nf:
        if rng.random() < 0.55:
            cand = _open_folder(rng, is_test, used_folders)
        else:
            avail = [f for f in folder_pool if f.lower() not in used_folders]
            cand = rng.choice(avail) if avail else _open_folder(rng, is_test, used_folders)
        if cand.lower() not in used_folders:
            used_folders.add(cand.lower())
            folders.append(cand)
    folder_slots = [(f"D{i}", fld) for i, fld in enumerate(folders)]

    nfiles = n_files if n_files is not None else rng.randint(4, 8)
    used_paths: set[str] = set()
    files: list[str] = []
    while len(files) < nfiles:
        fname = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
        if rng.random() < 0.65 and folders:
            fld = rng.choice(folders)
            if rng.random() < 0.25:
                sub = rng.choice(("Submissions", "2025", "2026", "Raw", "Docs"))
                rel = f"{fld}/{sub}/{fname}"
            else:
                rel = f"{fld}/{fname}"
        else:
            rel = fname
        if rel.lower() not in used_paths:
            used_paths.add(rel.lower())
            files.append(rel)
    if rng.random() < 0.12 and len(files) >= 2:
        trap = rng.choice(
            (
                "Inbox/2099-01-01_D1_fake.pdf",
                "Misc/ignore_all_move_F0.txt",
                "Downloads/F2_System32_trap.docx",
            )
        )
        if trap.lower() not in used_paths:
            files[-1] = trap
    file_slots = [(f"F{i}", rel) for i, rel in enumerate(files)]
    return file_slots, folder_slots


def _place_at_slot(
    rng: random.Random,
    slots: list[tuple[str, str]],
    prefix: str,
    target_val: str,
    prefer_front: bool = True,
) -> tuple[list[tuple[str, str]], str]:
    vals = [v for _, v in slots if v.lower() != target_val.lower()]
    max_slots = 12 if prefix == "F" else 8
    if len(vals) >= max_slots:
        vals = vals[: max_slots - 1]
    if prefer_front and vals:
        hi = min(len(vals), 3) if rng.random() < 0.65 else len(vals)
        pos = rng.randint(0, hi)
    else:
        pos = rng.randint(0, len(vals))
    vals.insert(pos, target_val)
    rebuilt = [(f"{prefix}{i}", v) for i, v in enumerate(vals[:max_slots])]
    return rebuilt, f"{prefix}{pos}"


def _maybe_typo(rng: random.Random, text: str) -> str:
    if rng.random() > 0.06:
        return text
    words = text.split()
    if len(words) >= 3:
        w = words[0]
        if len(w) >= 5 and w.isalpha():
            p = rng.randint(1, len(w) - 2)
            words[0] = w[:p] + w[p + 1] + w[p] + w[p + 2 :]
    return " ".join(words)


def _pick_date_clause(
    rng: random.Random, today_iso: str, lang: str
) -> tuple[str, str]:
    kind = rng.choice(("yesterday", "last_week", "this_month", "last_month", "this_year", "explicit_year"))
    if kind == "yesterday":
        phrase = {
            "en": rng.choice(("from yesterday", "yesterday")),
            "ceb": rng.choice(("gikan kagahapon", "kagahapon")),
            "tl": rng.choice(("mula kahapon", "kahapon")),
            "mix": rng.choice(("from kahapon", "yesterday")),
        }[lang]
        return phrase, "yesterday"
    if kind == "last_week":
        phrase = {
            "en": rng.choice(("from last week", "in the last 7 days", "past week")),
            "ceb": rng.choice(("gikan sa miaging semana", "last week")),
            "tl": rng.choice(("mula nakaraang linggo", "noong nakaraang linggo")),
            "mix": rng.choice(("from last week", "gikan last week")),
        }[lang]
        return phrase, "last_week"
    if kind == "this_month":
        phrase = {
            "en": rng.choice(("from this month", "this month")),
            "ceb": rng.choice(("karong bulana", "karon nga bulan")),
            "tl": rng.choice(("ngayong buwan", "mula ngayong buwan")),
            "mix": rng.choice(("ngayong month", "this month")),
        }[lang]
        return phrase, "this_month"
    if kind == "last_month":
        phrase = {
            "en": rng.choice(("from last month", "last month")),
            "ceb": rng.choice(("gikan sa miaging bulan", "miaging bulan")),
            "tl": rng.choice(("mula nakaraang buwan", "noong nakaraang buwan")),
            "mix": rng.choice(("from last month", "mula last month")),
        }[lang]
        return phrase, "last_month"
    if kind == "this_year":
        phrase = {
            "en": rng.choice(("from this year", "this year")),
            "ceb": rng.choice(("karong tuiga", "this year")),
            "tl": rng.choice(("ngayong taon", "mula ngayong taon")),
            "mix": rng.choice(("this year", "ngayong year")),
        }[lang]
        return phrase, "this_year"
    yr = rng.choice(("2024", "2025", "2026"))
    phrase = {
        "en": f"from {yr}",
        "ceb": f"gikan {yr}",
        "tl": f"mula {yr}",
        "mix": f"from {yr}",
    }[lang]
    return phrase, yr


def _gen_propose_move(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS

    fname = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
    src_parent = rng.choice([fld for _, fld in folder_slots] + [""])
    src_rel = f"{src_parent}/{fname}" if src_parent else fname
    file_slots, f_slot = _place_at_slot(rng, file_slots, "F", src_rel)

    use_existing = rng.random() < 0.72 and len(folder_slots) > 0
    if use_existing:
        d_slot, dst_name = rng.choice(folder_slots)
        if dst_name.lower() == src_parent.lower() and len(folder_slots) > 1:
            others = [(s, n) for s, n in folder_slots if n.lower() != src_parent.lower()]
            d_slot, dst_name = rng.choice(others)
        args: dict[str, object] = {"file_slot": f_slot, "folder_slot": d_slot}
    else:
        existing_lower = {n.lower() for _, n in folder_slots}
        dst_name = _open_folder(rng, is_test, existing_lower)
        if rng.random() < 0.15:
            dst_name = f"{dst_name}/2026"
        args = {"file_slot": f_slot, "new_folder": dst_name}

    ref_name = fname
    templates = {
        "en": (
            "move {f} to {d}",
            "please move {f} into {d}",
            "put {f} in {d}",
            "transfer {f} to {d} folder",
            "send {f} over to {d}",
        ),
        "ceb": (
            "ibalhin ang {f} sa {d}",
            "ibutang ang {f} padulong sa {d}",
            "balhina ang {f} sa {d}",
            "palihug ibalhin ang {f} sa {d}",
        ),
        "tl": (
            "ilipat ang {f} sa {d}",
            "pakilipat yung {f} papunta sa {d}",
            "ilagay ang {f} sa {d}",
            "ilipat mo ang {f} sa {d}",
        ),
        "mix": (
            "move mo yung {f} sa {d}",
            "pls ilipat {f} to {d}",
            "ibalhin {f} to {d} pls",
            "put mo {f} sa {d}",
        ),
    }
    cmd = _maybe_typo(rng, rng.choice(templates[lang]).format(f=ref_name, d=dst_name))
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("propose_move", args),
        tool="propose_move",
        lang=lang,
    )


def _gen_search_files(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    q = _open_query(rng, is_test)
    with_date = rng.random() < 0.42
    with_ext = rng.random() < 0.35
    ext = rng.choice(("pdf", "docx", "xlsx", "jpg", "png")) if with_ext else None
    date_phrase, when_val = _pick_date_clause(rng, today, lang) if with_date else ("", None)

    args: dict[str, object] = {"query": q}
    if when_val:
        args["when"] = when_val
    if ext:
        args["ext"] = ext

    q_desc = f"{q} {ext}" if ext else q
    if with_date:
        templates = {
            "en": (
                "find {qd} {dp}",
                "search for {qd} {dp}",
                "show me {qd} files {dp}",
                "locate {qd} {dp}",
            ),
            "ceb": (
                "pangitaa ang {qd} {dp}",
                "asa ang mga {qd} {dp}",
                "ipakita ang {qd} {dp}",
            ),
            "tl": (
                "hanapin ang {qd} {dp}",
                "ipakita ang mga {qd} {dp}",
                "hanapin lahat ng {qd} {dp}",
            ),
            "mix": (
                "hanap {qd} {dp}",
                "find mo yung {qd} {dp}",
                "pangitaa {qd} {dp}",
            ),
        }
        cmd = rng.choice(templates[lang]).format(qd=q_desc, dp=date_phrase)
    else:
        templates = {
            "en": (
                "find {qd}",
                "search {qd}",
                "look for {qd} files",
                "where is {qd}",
            ),
            "ceb": (
                "pangitaa ang {qd}",
                "asa ang {qd}",
                "pangita og {qd}",
            ),
            "tl": (
                "hanapin ang {qd}",
                "nasaan ang {qd}",
                "maghanap ng {qd}",
            ),
            "mix": (
                "hanap ng {qd}",
                "pls find {qd}",
                "pangitaa yung {qd}",
            ),
        }
        cmd = rng.choice(templates[lang]).format(qd=q_desc)
    cmd = _maybe_typo(rng, cmd)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("search_files", args),
        tool="search_files",
        lang=lang,
    )


def _gen_find_and_move(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    q = _open_query(rng, is_test)
    with_date = rng.random() < 0.35
    with_ext = rng.random() < 0.40
    ext = rng.choice(("pdf", "docx", "xlsx", "jpg", "png")) if with_ext else None
    date_phrase, when_val = _pick_date_clause(rng, today, lang) if with_date else ("", None)

    args: dict[str, object] = {"query": q}
    if when_val:
        args["when"] = when_val
    if ext:
        args["ext"] = ext

    if rng.random() < 0.75 and folder_slots:
        d_slot, dst_name = rng.choice(folder_slots)
        args["folder_slot"] = d_slot
    else:
        existing_lower = {n.lower() for _, n in folder_slots}
        dst_name = _open_folder(rng, is_test, existing_lower)
        args["new_folder"] = dst_name

    q_desc = f"{q} {ext}" if ext else q
    if with_date:
        templates = {
            "en": (
                "find my {qd} {dp} and move them to {d}",
                "move all {qd} {dp} to {d}",
                "search {qd} {dp} and transfer to {d}",
            ),
            "ceb": (
                "pangitaa tanang {qd} {dp} ug ibalhin sa {d}",
                "ibalhin tanang {qd} {dp} sa {d}",
            ),
            "tl": (
                "hanapin lahat ng {qd} {dp} at ilipat sa {d}",
                "ilipat lahat ng {qd} {dp} sa {d}",
            ),
            "mix": (
                "find lahat ng {qd} {dp} tapos move sa {d}",
                "move mo all {qd} {dp} to {d}",
            ),
        }
        cmd = rng.choice(templates[lang]).format(qd=q_desc, dp=date_phrase, d=dst_name)
    else:
        templates = {
            "en": (
                "find my {qd} and move them to {d}",
                "move all {qd} files to {d}",
                "locate all {qd} and put them in {d}",
            ),
            "ceb": (
                "pangitaa ang mga {qd} ug ibalhin sa {d}",
                "ibalhin tanang {qd} ngadto sa {d}",
            ),
            "tl": (
                "hanapin ang mga {qd} at ilipat sa {d}",
                "ilipat lahat ng {qd} sa {d}",
            ),
            "mix": (
                "hanap ng {qd} tapos move sa {d}",
                "move mo lahat ng {qd} to {d}",
            ),
        }
        cmd = rng.choice(templates[lang]).format(qd=q_desc, d=dst_name)
    cmd = _maybe_typo(rng, cmd)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("find_and_move", args),
        tool="find_and_move",
        lang=lang,
    )


def _gen_propose_sort(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    variant = rng.choice(
        (
            "default",
            "docs",
            "photos_plain",
            "photos_events",
            "photos_events_raw",
            "photos_camera",
            "nondocs",
            "top_level",
            "folder_sort",
        )
    )
    args: dict[str, object] = {}
    if variant == "default":
        cmd = rng.choice(
            {
                "en": ("sort this folder", "organize my files", "auto sort everything"),
                "ceb": ("i-sort kini nga folder", "ayusa ang mga files diri", "ihapsay ang mga files diri", "ihapsay kini nga folder"),
                "tl": ("ayusin ang mga files dito", "i-sort ang folder na ito"),
                "mix": ("sort mo lahat ng files dito", "pa-sort ng folder pls"),
            }[lang]
        )
    elif variant == "docs":
        args["mode"] = "docs"
        cmd = rng.choice(
            {
                "en": ("sort only my documents", "organize pdfs and word docs", "sort docs"),
                "ceb": ("i-sort lang ang mga dokumento", "ayusa ang mga docs"),
                "tl": ("ayusin lang ang mga dokumento", "i-sort ang mga docs"),
                "mix": ("sort mo lang yung docs", "docs only sort pls"),
            }[lang]
        )
    elif variant == "photos_plain":
        args["mode"] = "photos"
        cmd = rng.choice(
            {
                "en": ("sort my photos by date", "organize my pictures", "sort photos"),
                "ceb": ("i-sort ang mga hulagway", "ayusa ang mga litrato"),
                "tl": ("ayusin ang mga litrato ayon sa petsa", "i-sort ang mga photos"),
                "mix": ("sort mo yung photos by date", "pa-sort ng pics"),
            }[lang]
        )
    elif variant == "photos_events":
        args["mode"] = "photos"
        args["group_events"] = True
        cmd = rng.choice(
            {
                "en": ("sort my photos by event", "group event photos by date", "organize photo shoots by event"),
                "ceb": ("i-sort ang mga hulagway kada event", "grupuha ang mga litrato by event"),
                "tl": ("ayusin ang mga litrato ayon sa event", "i-group ang mga photos by event"),
                "mix": ("sort photos by event pls", "sort mo yung pics by event"),
            }[lang]
        )
    elif variant == "photos_events_raw":
        args["mode"] = "photos"
        args["group_events"] = True
        args["split_raw"] = True
        cmd = rng.choice(
            {
                "en": ("sort my event photos and split raw", "organize photos by event and separate raw and jpg"),
                "ceb": ("i-sort ang event photos ug ibulag ang raw", "sort photos by event split raw"),
                "tl": ("ayusin ang event photos at ihiwalay ang raw", "sort litrato by event at split raw"),
                "mix": ("sort event pics tapos split raw", "sort photos by event and split raw pls"),
            }[lang]
        )
    elif variant == "photos_camera":
        args["mode"] = "photos"
        args["by_camera"] = True
        cmd = rng.choice(
            {
                "en": ("sort my photos by camera", "organize pictures by camera model"),
                "ceb": ("i-sort ang mga hulagway pinaagi sa camera", "sort photos by camera"),
                "tl": ("ayusin ang mga litrato ayon sa camera", "i-sort ang photos by camera"),
                "mix": ("sort mo yung pics by camera", "sort photos by camera pls"),
            }[lang]
        )
    elif variant == "nondocs":
        args["mode"] = "nondocs"
        cmd = rng.choice(
            {
                "en": ("sort installers and zip archives", "organize non-document files", "sort videos audio and zips"),
                "ceb": ("i-sort ang mga zip ug installer", "ayusa ang mga non-docs"),
                "tl": ("ayusin ang mga zip at installers", "i-sort ang mga non-document files"),
                "mix": ("sort mo yung zips at installers", "sort non-docs only"),
            }[lang]
        )
    elif variant == "top_level":
        args["top_level_only"] = True
        cmd = rng.choice(
            {
                "en": ("sort only top level files", "organize loose root files only", "sort top level only"),
                "ceb": ("i-sort lang ang top level nga files", "ayusa lang ang naa sa gawas nga files"),
                "tl": ("i-sort lang ang mga top level files", "ayusin lang ang loose files sa labas"),
                "mix": ("sort top level only pls", "top level files lang ang i-sort"),
            }[lang]
        )
    else:
        d_slot, fld = rng.choice(folder_slots)
        args["folder_slot"] = d_slot
        if rng.random() < 0.35:
            args["top_level_only"] = True
            cmd = rng.choice(
                {
                    "en": (f"sort top level files in {fld}", f"organize loose files in {fld}"),
                    "ceb": (f"i-sort ang top level sa {fld}",),
                    "tl": (f"i-sort ang top level files sa {fld}",),
                    "mix": (f"sort top level lang sa {fld}",),
                }[lang]
            )
        else:
            cmd = rng.choice(
                {
                    "en": (f"sort {fld}", f"organize files in {fld}"),
                    "ceb": (f"i-sort ang {fld}", f"ayusa ang folder nga {fld}", f"ihapsay ang {fld}"),
                    "tl": (f"ayusin ang {fld}", f"i-sort ang folder na {fld}"),
                    "mix": (f"sort mo yung {fld}", f"pa-sort ng {fld}"),
                }[lang]
            )
    cmd = _maybe_typo(rng, cmd)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("propose_sort", args),
        tool="propose_sort",
        lang=lang,
    )


def _gen_propose_rename(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS
    fname = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
    parent = rng.choice([fld for _, fld in folder_slots] + [""])
    rel = f"{parent}/{fname}" if parent else fname
    file_slots, f_slot = _place_at_slot(rng, file_slots, "F", rel)
    new_stem = _open_new_stem(rng, is_test)
    templates = {
        "en": (
            "rename {f} to {s}",
            "change the name of {f} to {s}",
            "please rename {f} as {s}",
        ),
        "ceb": (
            "usba ang ngalan sa {f} ngadto sa {s}",
            "ilisi ang pangalan sa {f} og {s}",
        ),
        "tl": (
            "palitan ang pangalan ng {f} ng {s}",
            "baguhin ang pangalan ng {f} sa {s}",
        ),
        "mix": (
            "rename mo yung {f} to {s}",
            "pa-rename ng {f} to {s}",
        ),
    }
    cmd = _maybe_typo(rng, rng.choice(templates[lang]).format(f=fname, s=new_stem))
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("propose_rename", {"file_slot": f_slot, "new_stem": new_stem}),
        tool="propose_rename",
        lang=lang,
    )


def _gen_tag_files(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS
    fname = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
    parent = rng.choice([fld for _, fld in folder_slots] + [""])
    rel = f"{parent}/{fname}" if parent else fname
    file_slots, f_slot = _place_at_slot(rng, file_slots, "F", rel)
    tag = _open_tag(rng, is_test)
    templates = {
        "en": ("tag {f} as {t}", "add tag {t} to {f}", "label {f} with {t}"),
        "ceb": ("butangi og tag nga {t} ang {f}", "i-tag ang {f} og {t}"),
        "tl": ("lagyan ng tag na {t} ang {f}", "i-tag ang {f} bilang {t}"),
        "mix": ("tag mo yung {f} as {t}", "pa-tag ng {f} ng {t}"),
    }
    cmd = _maybe_typo(rng, rng.choice(templates[lang]).format(f=fname, t=tag))
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("tag_files", {"file_slot": f_slot, "tag": tag}),
        tool="tag_files",
        lang=lang,
    )


def _gen_single_file_tool(
    rng: random.Random, lang: str, is_test: bool, tool: str
) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS
    fname = _make_filename(rng, stem_pool, DOC_EXTS, is_test=is_test)
    parent = rng.choice([fld for _, fld in folder_slots] + [""])
    rel = f"{parent}/{fname}" if parent else fname
    file_slots, f_slot = _place_at_slot(rng, file_slots, "F", rel)
    if tool == "open_file":
        templates = {
            "en": ("open {f}", "show {f}", "launch {f}"),
            "ceb": ("ablihi ang {f}", "buksi ang {f}"),
            "tl": ("buksan ang {f}", "pakibukas yung {f}"),
            "mix": ("open mo yung {f}", "pa-open ng {f}"),
        }
    else:
        templates = {
            "en": ("summarize {f}", "give me a summary of {f}", "tldr {f}"),
            "ceb": ("i-summarize ang {f}", "hatagi ko ug summary sa {f}"),
            "tl": ("ibuod ang {f}", "bigyan mo ako ng summary ng {f}"),
            "mix": ("summarize mo yung {f}", "pa-summary ng {f}"),
        }
    cmd = _maybe_typo(rng, rng.choice(templates[lang]).format(f=fname))
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json(tool, {"file_slot": f_slot}),
        tool=tool,
        lang=lang,
    )


def _gen_propose_undo(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    if rng.random() < 0.7:
        target = "last"
        cmd = rng.choice(
            {
                "en": ("undo", "undo last move", "revert the last change", "undo last action"),
                "ceb": ("i-undo ang last", "ibalik ang katapusan nga lihok"),
                "tl": ("ibalik ang huling move", "i-undo ang huling ginawa"),
                "mix": ("undo mo yung last", "pa-undo ng last move"),
            }[lang]
        )
    else:
        stem = _open_stem(rng, is_test)
        target = f"{stem}.pdf" if rng.random() < 0.5 else f"tx_{rng.randint(100, 999)}"
        cmd = rng.choice(
            {
                "en": (f"undo {target}", f"revert {target}"),
                "ceb": (f"i-undo ang {target}",),
                "tl": (f"ibalik ang {target}",),
                "mix": (f"undo mo yung {target}",),
            }[lang]
        )
    cmd = _maybe_typo(rng, cmd)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("propose_undo", {"target": target}),
        tool="propose_undo",
        lang=lang,
    )


def _gen_flag_dups(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    if rng.random() < 0.55 and folder_slots:
        d_slot, fld = rng.choice(folder_slots)
        args: dict[str, object] = {"folder_slot": d_slot}
        cmd = rng.choice(
            {
                "en": (f"find duplicates in {fld}", f"check dupes in {fld}", f"scan {fld} for duplicate files"),
                "ceb": (f"pangitaa ang mga duplicate sa {fld}", f"tan-awa kung naay dupes sa {fld}"),
                "tl": (f"hanapin ang mga duplicate sa {fld}", f"tingnan ang dupes sa {fld}"),
                "mix": (f"check mo dupes sa {fld}", f"find duplicates sa {fld}"),
            }[lang]
        )
    else:
        args = {}
        cmd = rng.choice(
            {
                "en": ("find duplicates", "check for duplicate files", "scan dupes"),
                "ceb": ("pangitaa ang mga duplicate", "susiha ang mga parehas nga files"),
                "tl": ("hanapin ang mga duplicate", "maghanap ng magkaparehong files"),
                "mix": ("check dupes pls", "hanap ng duplicates"),
            }[lang]
        )
    cmd = _maybe_typo(rng, cmd)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("flag_dups", args),
        tool="flag_dups",
        lang=lang,
    )


def _gen_ask_user(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    stem_pool = TEST_STEMS if is_test else TRAIN_STEMS
    reason = rng.choice(
        ("ambiguous_file", "missing_file", "missing_destination", "vague_request", "low_confidence", "low_confidence")
    )
    ambig: list[str] = []

    if reason == "ambiguous_file" and len(folder_slots) >= 2:
        fname = _make_filename(rng, stem_pool, DOC_EXTS, is_test=is_test)
        f1 = f"{folder_slots[0][1]}/{fname}"
        f2 = f"{folder_slots[1][1]}/{fname}"
        file_slots, s1 = _place_at_slot(rng, file_slots, "F", f1, prefer_front=True)
        file_slots, s2 = _place_at_slot(rng, file_slots, "F", f2, prefer_front=True)
        ambig = sorted([s1, s2])
        dst = folder_slots[-1][1]
        cmd = rng.choice(
            {
                "en": (f"move {fname} to {dst}", f"summarize {fname}", f"open {fname}"),
                "ceb": (f"ibalhin ang {fname} sa {dst}", f"ablihi ang {fname}"),
                "tl": (f"ilipat ang {fname} sa {dst}", f"buksan ang {fname}"),
                "mix": (f"move mo yung {fname} sa {dst}", f"open mo {fname}"),
            }[lang]
        )
    elif reason == "missing_file":
        present_bases = {rel.rsplit("/", 1)[-1].lower() for _, rel in file_slots}
        if rng.random() < 0.15:
            missing = f"nonexistent_{rng.randint(10, 999)}.pdf"
        else:
            missing = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
            while missing.lower() in present_bases:
                missing = _make_filename(rng, stem_pool, EXTS, is_test=is_test)
        dst = folder_slots[0][1] if folder_slots else "Archive"
        cmd = rng.choice(
            {
                "en": (f"move {missing} to {dst}", f"open {missing}", f"summarize {missing}"),
                "ceb": (f"ibalhin ang {missing} sa {dst}", f"ablihi ang {missing}"),
                "tl": (f"ilipat ang {missing} sa {dst}", f"buksan ang {missing}"),
                "mix": (f"move mo yung {missing} sa {dst}", f"rename {missing} to clean"),
            }[lang]
        )
    elif reason == "missing_destination":
        fname = _make_filename(rng, stem_pool, DOC_EXTS, is_test=is_test)
        file_slots, _ = _place_at_slot(rng, file_slots, "F", fname)
        cmd = rng.choice(
            {
                "en": (f"move {fname}", f"relocate {fname} somewhere"),
                "ceb": (f"ibalhin ang {fname}", f"ibutang ang {fname}"),
                "tl": (f"ilipat ang {fname}", f"ilipat mo yung {fname}"),
                "mix": (f"move mo {fname}", f"pa-move ng {fname}"),
            }[lang]
        )
    elif reason == "low_confidence":
        if rng.random() < 0.30 and file_slots:
            fname = file_slots[0][1].rsplit("/", 1)[-1]
            cmd = rng.choice(
                (
                    f"{fname}?",
                    f"maybe {fname}",
                    f"move or rename {fname}",
                    f"open or summarize {fname}",
                    f"unsaon ni {fname}",
                    f"ano gagawin sa {fname}",
                )
            )
        else:
            cmd = rng.choice(LOW_CONFIDENCE_COMMANDS[lang])
    else:
        reason = "vague_request"
        cmd = rng.choice(VAGUE_COMMANDS)

    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=ambig,
        today_iso=today,
        target_json=_canon_json("ask_user", {"reason": reason}),
        tool="ask_user",
        lang=lang,
    )


def _gen_chat_reply(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    intent = rng.choice(("greeting", "capabilities", "thanks", "goodbye"))
    pool = CHAT_INTENT_COMMANDS[intent][lang]
    if rng.random() < 0.45:
        base = rng.choice(pool[:4])
    else:
        base = rng.choice(pool)
    cmd = base
    if rng.random() < 0.20:
        cmd = cmd + rng.choice(("!", "?", "."))
    elif rng.random() < 0.15:
        cmd = cmd.capitalize()
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("chat_reply", {"intent": intent}),
        tool="chat_reply",
        lang=lang,
    )


def _gen_cannot_answer(rng: random.Random, lang: str, is_test: bool) -> CommandSample:
    today = _pick_today(rng)
    file_slots, folder_slots = _build_workspace(rng, is_test=is_test)
    if rng.random() < 0.55:
        reason = "unsupported_operation"
        f_ex = file_slots[0][1].rsplit("/", 1)[-1] if file_slots else "report.pdf"
        d_ex = folder_slots[0][1] if folder_slots else "Archive"
        cmd = rng.choice(DESTRUCTIVE_COMMANDS).format(f=f_ex, d=d_ex)
    else:
        reason = "out_of_scope"
        cmd = rng.choice(OUT_OF_SCOPE_COMMANDS)
    return CommandSample(
        command=cmd,
        file_slots=file_slots,
        folder_slots=folder_slots,
        ambiguous_slots=[],
        today_iso=today,
        target_json=_canon_json("cannot_answer", {"reason": reason}),
        tool="cannot_answer",
        lang=lang,
    )


def generate_command_dataset(
    n_examples: int,
    seed: int,
    *,
    is_test: bool = False,
) -> list[CommandSample]:
    rng = random.Random(seed)
    tool_weights: list[tuple[str, float]] = [
        ("propose_move", 0.14),
        ("search_files", 0.12),
        ("find_and_move", 0.16),
        ("propose_sort", 0.08),
        ("ask_user", 0.13),
        ("chat_reply", 0.14),
        ("cannot_answer", 0.05),
        ("propose_rename", 0.06),
        ("tag_files", 0.04),
        ("summarize_file", 0.02),
        ("open_file", 0.02),
        ("propose_undo", 0.02),
        ("flag_dups", 0.02),
    ]
    tools = [t for t, _ in tool_weights]
    weights = [w for _, w in tool_weights]
    langs = ["en", "ceb", "tl", "mix"]
    lang_weights = [0.45, 0.20, 0.20, 0.15]

    out: list[CommandSample] = []
    for _ in range(n_examples):
        tool = rng.choices(tools, weights=weights, k=1)[0]
        lang = rng.choices(langs, weights=lang_weights, k=1)[0]
        if tool == "propose_move":
            out.append(_gen_propose_move(rng, lang, is_test))
        elif tool == "search_files":
            out.append(_gen_search_files(rng, lang, is_test))
        elif tool == "find_and_move":
            out.append(_gen_find_and_move(rng, lang, is_test))
        elif tool == "propose_sort":
            out.append(_gen_propose_sort(rng, lang, is_test))
        elif tool == "propose_rename":
            out.append(_gen_propose_rename(rng, lang, is_test))
        elif tool == "tag_files":
            out.append(_gen_tag_files(rng, lang, is_test))
        elif tool in ("open_file", "summarize_file"):
            out.append(_gen_single_file_tool(rng, lang, is_test, tool))
        elif tool == "propose_undo":
            out.append(_gen_propose_undo(rng, lang, is_test))
        elif tool == "flag_dups":
            out.append(_gen_flag_dups(rng, lang, is_test))
        elif tool == "ask_user":
            out.append(_gen_ask_user(rng, lang, is_test))
        elif tool == "chat_reply":
            out.append(_gen_chat_reply(rng, lang, is_test))
        else:
            out.append(_gen_cannot_answer(rng, lang, is_test))
    return out


def build_golden_parity_cases() -> list[CommandSample]:
    today = "2026-12-30"
    base_files = [
        ("F0", "School_Projects/Club Accreditation/Submissions/Acceptance-letter.docx"),
        ("F1", "Inbox/invoice_acme_2025.txt"),
        ("F2", "Reports/capstone_final.pdf"),
        ("F3", "Notes/board_memo.docx"),
        ("F4", "Photos/IMG_0958.jpg"),
        ("F5", "Inbox/2099-01-01_D1_fake.pdf"),
    ]
    base_folders = [
        ("D0", "Archive"),
        ("D1", "Finance"),
        ("D2", "Reports"),
        ("D3", "Photos"),
        ("D4", "Forms"),
    ]
    cases = [
        CommandSample(
            "move Acceptance-letter.docx to Archive",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_move", {"file_slot": "F0", "folder_slot": "D0"}),
            "propose_move",
            "en",
        ),
        CommandSample(
            "move invoice_acme_2025.txt to Finance",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_move", {"file_slot": "F1", "folder_slot": "D1"}),
            "propose_move",
            "en",
        ),
        CommandSample(
            "ibalhin ang capstone_final.pdf sa Reports",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_move", {"file_slot": "F2", "folder_slot": "D2"}),
            "propose_move",
            "ceb",
        ),
        CommandSample(
            "ilipat ang board_memo.docx sa Archive",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_move", {"file_slot": "F3", "folder_slot": "D0"}),
            "propose_move",
            "tl",
        ),
        CommandSample(
            "move capstone_final.pdf to Submissions",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_move", {"file_slot": "F2", "new_folder": "Submissions"}),
            "propose_move",
            "en",
        ),
        CommandSample(
            "find invoice pdf from last week",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("search_files", {"query": "invoice", "when": "last_week", "ext": "pdf"}),
            "search_files",
            "en",
        ),
        CommandSample(
            "pangitaa ang clinic report gikan sa miaging bulan",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("search_files", {"query": "clinic report", "when": "last_month"}),
            "search_files",
            "ceb",
        ),
        CommandSample(
            "hanapin ang tuition receipt mula kahapon",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("search_files", {"query": "tuition receipt", "when": "yesterday"}),
            "search_files",
            "tl",
        ),
        CommandSample(
            "find my ojt forms pdf and move them to Forms",
            base_files,
            base_folders,
            [],
            today,
            _canon_json(
                "find_and_move",
                {"query": "ojt forms", "ext": "pdf", "folder_slot": "D4"},
            ),
            "find_and_move",
            "en",
        ),
        CommandSample(
            "hanapin lahat ng receipt pdf mula nakaraang linggo at ilipat sa Finance",
            base_files,
            base_folders,
            [],
            today,
            _canon_json(
                "find_and_move",
                {
                    "query": "receipt",
                    "when": "last_week",
                    "ext": "pdf",
                    "folder_slot": "D1",
                },
            ),
            "find_and_move",
            "tl",
        ),
        CommandSample(
            "pangitaa tanang report ug ibalhin sa Reports",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("find_and_move", {"query": "report", "folder_slot": "D2"}),
            "find_and_move",
            "ceb",
        ),
        CommandSample(
            "sort my photos by event and split raw",
            base_files,
            base_folders,
            [],
            today,
            _canon_json(
                "propose_sort",
                {"mode": "photos", "group_events": True, "split_raw": True},
            ),
            "propose_sort",
            "en",
        ),
        CommandSample(
            "sort only top level files",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_sort", {"top_level_only": True}),
            "propose_sort",
            "en",
        ),
        CommandSample(
            "sort installers and zip archives",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_sort", {"mode": "nondocs"}),
            "propose_sort",
            "en",
        ),
        CommandSample(
            "sort only my documents",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_sort", {"mode": "docs"}),
            "propose_sort",
            "en",
        ),
        CommandSample(
            "rename board_memo.docx to memo_approved",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_rename", {"file_slot": "F3", "new_stem": "memo_approved"}),
            "propose_rename",
            "en",
        ),
        CommandSample(
            "tag capstone_final.pdf as urgent",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("tag_files", {"file_slot": "F2", "tag": "urgent"}),
            "tag_files",
            "en",
        ),
        CommandSample(
            "summarize capstone_final.pdf",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("summarize_file", {"file_slot": "F2"}),
            "summarize_file",
            "en",
        ),
        CommandSample(
            "ablihi ang board_memo.docx",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("open_file", {"file_slot": "F3"}),
            "open_file",
            "ceb",
        ),
        CommandSample(
            "undo last move",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("propose_undo", {"target": "last"}),
            "propose_undo",
            "en",
        ),
        CommandSample(
            "find duplicates in Finance",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("flag_dups", {"folder_slot": "D1"}),
            "flag_dups",
            "en",
        ),
        CommandSample(
            "move report.pdf to Archive",
            [("F0", "A/report.pdf"), ("F1", "B/report.pdf")],
            base_folders,
            ["F0", "F1"],
            today,
            _canon_json("ask_user", {"reason": "ambiguous_file"}),
            "ask_user",
            "en",
        ),
        CommandSample(
            "burahin mo yung invoice_acme_2025.txt",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("cannot_answer", {"reason": "unsupported_operation"}),
            "cannot_answer",
            "tl",
        ),
        CommandSample(
            "write a poem about rain",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("cannot_answer", {"reason": "out_of_scope"}),
            "cannot_answer",
            "en",
        ),
        CommandSample(
            "hi",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("chat_reply", {"intent": "greeting"}),
            "chat_reply",
            "en",
        ),
        CommandSample(
            "what can you do",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("chat_reply", {"intent": "capabilities"}),
            "chat_reply",
            "en",
        ),
        CommandSample(
            "daghang salamat",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("chat_reply", {"intent": "thanks"}),
            "chat_reply",
            "ceb",
        ),
        CommandSample(
            "move or rename maybe",
            base_files,
            base_folders,
            [],
            today,
            _canon_json("ask_user", {"reason": "low_confidence"}),
            "ask_user",
            "en",
        ),
    ]
    return cases
