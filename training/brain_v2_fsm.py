from __future__ import annotations

import json
import math
from typing import Sequence

import numpy as np
import torch

from brain_v2_model import BrainBpeTokenizer, SlotPointerDecoderV2

State = tuple[object, ...]
DEAD: State = ("DEAD",)
DONE: State = ("DONE",)

ALL_TOOLS: tuple[str, ...] = (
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
)

FILE_REQUIRED_TOOLS: frozenset[str] = frozenset(
    {"propose_move", "propose_rename", "tag_files", "open_file", "summarize_file"}
)

SORT_MODES: tuple[str, ...] = ("docs", "photos", "nondocs", "all")
WHEN_PRESETS: tuple[str, ...] = (
    "yesterday",
    "last_week",
    "this_month",
    "last_month",
    "this_year",
    "2023",
    "2024",
    "2025",
    "2026",
)
ASK_REASONS: tuple[str, ...] = (
    "vague_request",
    "ambiguous_file",
    "missing_file",
    "missing_destination",
    "low_confidence",
)
CANNOT_REASONS: tuple[str, ...] = ("out_of_scope", "unsupported_operation")
CHAT_INTENTS: tuple[str, ...] = ("greeting", "capabilities", "thanks", "goodbye")

_ALNUM = frozenset(
    list(range(0x30, 0x3A)) + list(range(0x41, 0x5B)) + list(range(0x61, 0x7B))
)
_LOWER_ALNUM = frozenset(list(range(0x30, 0x3A)) + list(range(0x61, 0x7B)))
_TAG_BYTES = _LOWER_ALNUM | frozenset({ord("_"), ord("-")})
_STEM_BYTES = _ALNUM | frozenset({ord(" "), ord("_"), ord("-"), ord(".")})
_JSON_ESC = frozenset({ord('"'), ord("\\"), ord("/")})


class _ByteTrie:
    def __init__(self, entries: Sequence[bytes]) -> None:
        self.children: list[dict[int, int]] = [{}]
        self.terminal: list[bool] = [False]
        for entry in entries:
            node = 0
            for b in entry:
                nxt = self.children[node].get(b)
                if nxt is None:
                    nxt = len(self.children)
                    self.children[node][b] = nxt
                    self.children.append({})
                    self.terminal.append(False)
                node = nxt
            self.terminal[node] = True


def _days_in_month(year: int, month: int) -> int:
    if month in (1, 3, 5, 7, 8, 10, 12):
        return 31
    if month in (4, 6, 9, 11):
        return 30
    leap = (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)
    return 29 if leap else 28


def _is_valid_date_prefix(prefix: str, max_year: int, min_date: str | None) -> bool:
    n = len(prefix)
    if n == 0:
        return True
    if n >= 1 and prefix[0] not in ("1", "2"):
        return False
    if n >= 2 and prefix[:2] not in ("19", "20"):
        return False
    if n >= 3 and not ("0" <= prefix[2] <= "9"):
        return False
    if n >= 4:
        if not ("0" <= prefix[3] <= "9"):
            return False
        yr = int(prefix[:4])
        if yr < 1900 or yr > max_year:
            return False
    if n >= 5 and prefix[4] != "-":
        return False
    if n >= 6 and prefix[5] not in ("0", "1"):
        return False
    if n >= 7:
        if not ("0" <= prefix[6] <= "9"):
            return False
        mo = int(prefix[5:7])
        if mo < 1 or mo > 12:
            return False
    if n >= 8 and prefix[7] != "-":
        return False
    if n >= 9 and prefix[8] not in ("0", "1", "2", "3"):
        return False
    if n == 10:
        if not ("0" <= prefix[9] <= "9"):
            return False
        yr = int(prefix[:4])
        mo = int(prefix[5:7])
        dy = int(prefix[8:10])
        if dy < 1 or dy > _days_in_month(yr, mo):
            return False
    if min_date is not None:
        if prefix < min_date[:n]:
            return False
    return True


def _step_utf8_free_str(
    next_state: State,
    non_empty: int,
    escaped: int,
    utf8_state: int,
    byte_len: int,
    max_bytes: int,
    byte_val: int,
) -> State:
    if utf8_state != 0:
        if byte_len + 1 > max_bytes:
            return DEAD
        if utf8_state == 1 and 0x80 <= byte_val <= 0xBF:
            return ("FREE", next_state, 1, 0, 0, byte_len + 1, max_bytes)
        if utf8_state == 2 and 0x80 <= byte_val <= 0xBF:
            return ("FREE", next_state, 1, 0, 1, byte_len + 1, max_bytes)
        if utf8_state == 3 and 0xA0 <= byte_val <= 0xBF:
            return ("FREE", next_state, 1, 0, 1, byte_len + 1, max_bytes)
        if utf8_state == 4 and 0x80 <= byte_val <= 0x9F:
            return ("FREE", next_state, 1, 0, 1, byte_len + 1, max_bytes)
        if utf8_state == 5 and 0x90 <= byte_val <= 0xBF:
            return ("FREE", next_state, 1, 0, 2, byte_len + 1, max_bytes)
        if utf8_state == 6 and 0x80 <= byte_val <= 0x8F:
            return ("FREE", next_state, 1, 0, 2, byte_len + 1, max_bytes)
        if utf8_state == 7 and 0x80 <= byte_val <= 0xBF:
            return ("FREE", next_state, 1, 0, 2, byte_len + 1, max_bytes)
        return DEAD

    if escaped == 1:
        if byte_val in _JSON_ESC and byte_len + 1 <= max_bytes:
            return ("FREE", next_state, 1, 0, 0, byte_len + 1, max_bytes)
        return DEAD

    if byte_val == ord('"'):
        return next_state if non_empty == 1 else DEAD

    if byte_len + 1 > max_bytes:
        return DEAD

    if byte_val == ord("\\"):
        return ("FREE", next_state, non_empty, 1, 0, byte_len + 1, max_bytes)

    if byte_val < 0x20 or byte_val == 0x7F:
        return DEAD

    next_ne = 1 if (non_empty == 1 or byte_val != 0x20) else 0
    if byte_val < 0x80:
        return ("FREE", next_state, next_ne, 0, 0, byte_len + 1, max_bytes)
    if 0xC2 <= byte_val <= 0xDF:
        return ("FREE", next_state, non_empty, 0, 1, byte_len + 1, max_bytes)
    if byte_val == 0xE0:
        return ("FREE", next_state, non_empty, 0, 3, byte_len + 1, max_bytes)
    if (0xE1 <= byte_val <= 0xEC) or (0xEE <= byte_val <= 0xEF):
        return ("FREE", next_state, non_empty, 0, 2, byte_len + 1, max_bytes)
    if byte_val == 0xED:
        return ("FREE", next_state, non_empty, 0, 4, byte_len + 1, max_bytes)
    if byte_val == 0xF0:
        return ("FREE", next_state, non_empty, 0, 5, byte_len + 1, max_bytes)
    if 0xF1 <= byte_val <= 0xF3:
        return ("FREE", next_state, non_empty, 0, 7, byte_len + 1, max_bytes)
    if byte_val == 0xF4:
        return ("FREE", next_state, non_empty, 0, 6, byte_len + 1, max_bytes)
    return DEAD


_STATIC_STATE_CACHE: dict[tuple[int, State], tuple[list[int], dict[int, State]]] = {}


class BrainActionFsmV2:
    def __init__(
        self,
        tokenizer: BrainBpeTokenizer,
        *,
        file_slots: Sequence[str],
        folder_slots: Sequence[str],
        max_year: int = 2026,
    ) -> None:
        self.tokenizer = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.eos_id = tokenizer.eos_id
        self.token_bytes = tokenizer.token_bytes
        self.max_year = max_year

        self.file_slot_ids = tuple(dict.fromkeys(file_slots))
        self.folder_slot_ids = tuple(dict.fromkeys(folder_slots))
        self.has_files = len(self.file_slot_ids) > 0
        self.has_folders = len(self.folder_slot_ids) > 0

        allowed_tools = tuple(
            t for t in ALL_TOOLS if self.has_files or t not in FILE_REQUIRED_TOOLS
        )
        self._tool_trie = _ByteTrie([t.encode("ascii") for t in allowed_tools])
        self._file_trie = (
            _ByteTrie([s.encode("ascii") for s in self.file_slot_ids])
            if self.has_files
            else None
        )
        self._folder_trie = (
            _ByteTrie([s.encode("ascii") for s in self.folder_slot_ids])
            if self.has_folders
            else None
        )
        self._sort_mode_trie = _ByteTrie([m.encode("ascii") for m in SORT_MODES])
        self._when_trie = _ByteTrie([w.encode("ascii") for w in WHEN_PRESETS])
        self._ask_trie = _ByteTrie([r.encode("ascii") for r in ASK_REASONS])
        self._cannot_trie = _ByteTrie([r.encode("ascii") for r in CANNOT_REASONS])
        self._chat_trie = _ByteTrie([c.encode("ascii") for c in CHAT_INTENTS])
        self._mask_cache: dict[State, tuple[list[int], dict[int, State]]] = {}

    def initial_state(self) -> State:
        return ("LIT", b'{"tool":"', 0, ("TOOL", 0))

    def _after_tool_name(self, tool: str) -> State:
        if tool == "search_files":
            return (
                "LIT",
                b',"args":{"query":"',
                0,
                ("FREE", ("SEARCH_OPT", 0, None), 0, 0, 0, 0, 120),
            )
        if tool == "propose_move":
            return (
                "LIT",
                b',"args":{"file_slot":"',
                0,
                ("FSLOT", 0, ("DEST_AFTER_Q",)),
            )
        if tool == "find_and_move":
            return (
                "LIT",
                b',"args":{"query":"',
                0,
                ("FREE", ("FAM_OPT", 0, None), 0, 0, 0, 0, 120),
            )
        if tool == "propose_sort":
            return ("LIT", b',"args":{', 0, ("SORT_OPT", 0, 0))
        if tool == "propose_rename":
            return (
                "LIT",
                b',"args":{"file_slot":"',
                0,
                (
                    "FSLOT",
                    0,
                    ("LIT", b',"new_stem":"', 0, ("STEM", 0, 0, ("LIT", b"}}\n", 0, DONE))),
                ),
            )
        if tool == "tag_files":
            return (
                "LIT",
                b',"args":{"file_slot":"',
                0,
                (
                    "FSLOT",
                    0,
                    ("LIT", b',"tag":"', 0, ("TAG", 0, ("LIT", b"}}\n", 0, DONE))),
                ),
            )
        if tool == "open_file":
            return (
                "LIT",
                b',"args":{"file_slot":"',
                0,
                ("FSLOT", 0, ("LIT", b"}}\n", 0, DONE)),
            )
        if tool == "summarize_file":
            return (
                "LIT",
                b',"args":{"file_slot":"',
                0,
                ("FSLOT", 0, ("LIT", b"}}\n", 0, DONE)),
            )
        if tool == "propose_undo":
            return (
                "LIT",
                b',"args":{"target":"',
                0,
                ("FREE", ("LIT", b"}}\n", 0, DONE), 0, 0, 0, 0, 120),
            )
        if tool == "flag_dups":
            return ("LIT", b',"args":{', 0, ("FLAG_OPT",))
        if tool == "ask_user":
            return (
                "LIT",
                b',"args":{"reason":"',
                0,
                ("TRIE_ENUM", "ask", 0, ("LIT", b"}}\n", 0, DONE)),
            )
        if tool == "cannot_answer":
            return (
                "LIT",
                b',"args":{"reason":"',
                0,
                ("TRIE_ENUM", "cannot", 0, ("LIT", b"}}\n", 0, DONE)),
            )
        if tool == "chat_reply":
            return (
                "LIT",
                b',"args":{"intent":"',
                0,
                ("TRIE_ENUM", "chat", 0, ("LIT", b"}}\n", 0, DONE)),
            )
        return DEAD

    def _step_byte(self, state: State, b: int) -> State:
        if state == DEAD or state == DONE:
            return DEAD
        kind = state[0]

        if kind == "LIT":
            lit: bytes = state[1]
            pos: int = state[2]
            nxt: State = state[3]
            if pos < len(lit) and b == lit[pos]:
                return nxt if pos + 1 == len(lit) else ("LIT", lit, pos + 1, nxt)
            return DEAD

        if kind == "TOOL":
            node: int = state[1]
            prefix = state[2] if len(state) > 2 else ""
            if b == ord('"'):
                if self._tool_trie.terminal[node]:
                    return self._after_tool_name(prefix)
                return DEAD
            nxt_node = self._tool_trie.children[node].get(b)
            if nxt_node is None:
                return DEAD
            return ("TOOL", nxt_node, prefix + chr(b))

        if kind == "FSLOT":
            if self._file_trie is None:
                return DEAD
            node = state[1]
            nxt = state[2]
            if b == ord('"'):
                return nxt if self._file_trie.terminal[node] else DEAD
            nxt_node = self._file_trie.children[node].get(b)
            return ("FSLOT", nxt_node, nxt) if nxt_node is not None else DEAD

        if kind == "DSLOT":
            if self._folder_trie is None:
                return DEAD
            node = state[1]
            nxt = state[2]
            if b == ord('"'):
                return nxt if self._folder_trie.terminal[node] else DEAD
            nxt_node = self._folder_trie.children[node].get(b)
            return ("DSLOT", nxt_node, nxt) if nxt_node is not None else DEAD

        if kind == "TRIE_ENUM":
            which: str = state[1]
            node = state[2]
            nxt = state[3]
            trie = (
                self._ask_trie
                if which == "ask"
                else self._cannot_trie
                if which == "cannot"
                else self._chat_trie
                if which == "chat"
                else self._when_trie
                if which == "when"
                else self._sort_mode_trie
            )
            if b == ord('"'):
                return nxt if trie.terminal[node] else DEAD
            nxt_node = trie.children[node].get(b)
            return ("TRIE_ENUM", which, nxt_node, nxt) if nxt_node is not None else DEAD

        if kind == "FREE":
            return _step_utf8_free_str(
                state[1], state[2], state[3], state[4], state[5], state[6], b
            )

        if kind == "DATE":
            prefix_s: str = state[1]
            min_date: str | None = state[2]
            cont_tag: str = state[3]
            cont_extra = state[4]
            if len(prefix_s) < 10:
                if b < 0x20 or b > 0x7E:
                    return DEAD
                cand = prefix_s + chr(b)
                if _is_valid_date_prefix(cand, self.max_year, min_date):
                    return ("DATE", cand, min_date, cont_tag, cont_extra)
                return DEAD
            if b == ord('"'):
                if cont_tag == "SEARCH_FROM":
                    return ("SEARCH_OPT", 1, prefix_s)
                if cont_tag == "SEARCH_TO":
                    return ("SEARCH_OPT", 2, prefix_s)
                if cont_tag == "FAM_FROM":
                    return ("FAM_OPT", 1, prefix_s)
                if cont_tag == "FAM_TO":
                    return ("FAM_OPT", 2, prefix_s)
                return DEAD
            return DEAD

        if kind == "EXT":
            cur_len: int = state[1]
            nxt = state[2]
            if b == ord('"'):
                return nxt if cur_len >= 1 else DEAD
            if cur_len < 8 and b in _LOWER_ALNUM:
                return ("EXT", cur_len + 1, nxt)
            return DEAD

        if kind == "TAG":
            cur_len = state[1]
            nxt = state[2]
            if b == ord('"'):
                return nxt if cur_len >= 1 else DEAD
            if cur_len == 0:
                return ("TAG", 1, nxt) if b in _LOWER_ALNUM else DEAD
            if cur_len < 40 and b in _TAG_BYTES:
                return ("TAG", cur_len + 1, nxt)
            return DEAD

        if kind == "STEM":
            cur_len = state[1]
            prev_ch = state[2]
            nxt = state[3]
            if b == ord('"'):
                if cur_len >= 1 and prev_ch not in (ord("."), ord(" ")):
                    return nxt
                return DEAD
            if cur_len == 0:
                return ("STEM", 1, b, nxt) if b in _ALNUM else DEAD
            if cur_len < 64 and b in _STEM_BYTES:
                if b == ord(".") and prev_ch == ord("."):
                    return DEAD
                return ("STEM", cur_len + 1, b, nxt)
            return DEAD

        if kind == "NEW_FOLDER":
            seg_len: int = state[1]
            slashes: int = state[2]
            prev_ch: int = state[3]
            nxt = state[4]
            if b == ord('"'):
                if seg_len >= 1 and prev_ch not in (ord("."), ord(" ")):
                    return nxt
                return DEAD
            if b == ord("/"):
                if seg_len >= 1 and slashes < 4 and prev_ch not in (ord("."), ord(" ")):
                    return ("NEW_FOLDER", 0, slashes + 1, b, nxt)
                return DEAD
            if seg_len == 0:
                return ("NEW_FOLDER", 1, slashes, b, nxt) if b in _ALNUM else DEAD
            if seg_len < 64 and b in _STEM_BYTES:
                if b == ord(".") and prev_ch == ord("."):
                    return DEAD
                return ("NEW_FOLDER", seg_len + 1, slashes, b, nxt)
            return DEAD

        if kind == "DEST_AFTER_Q":
            if b == ord(","):
                return ("DEST_KEY_OPEN",)
            return DEAD

        if kind == "DEST_KEY_OPEN":
            if b == ord('"'):
                return ("DEST_KEY_CHOOSE",)
            return DEAD

        if kind == "DEST_KEY_CHOOSE":
            if b == ord("f") and self.has_folders:
                return ("LIT", b'older_slot":"', 0, ("DSLOT", 0, ("LIT", b"}}\n", 0, DONE)))
            if b == ord("n"):
                return (
                    "LIT",
                    b'ew_folder":"',
                    0,
                    ("NEW_FOLDER", 0, 0, 0, ("LIT", b"}}\n", 0, DONE)),
                )
            return DEAD

        if kind == "SEARCH_OPT":
            stage: int = state[1]
            if b == ord("}"):
                return ("LIT", b"}\n", 0, DONE)
            if b == ord(",") and stage < 2:
                return ("SEARCH_KEY_Q", stage)
            return DEAD

        if kind == "SEARCH_KEY_Q":
            if b == ord('"'):
                return ("SEARCH_KEY_1", state[1])
            return DEAD

        if kind == "SEARCH_KEY_1":
            stage = state[1]
            if b == ord("w") and stage == 0:
                return ("LIT", b'hen":"', 0, ("TRIE_ENUM", "when", 0, ("SEARCH_OPT", 1, None)))
            if b == ord("e") and stage < 2:
                return ("LIT", b'xt":"', 0, ("EXT", 0, ("SEARCH_OPT", 2, None)))
            return DEAD

        if kind == "FAM_OPT":
            stage = state[1]
            if b == ord(","):
                return ("FAM_KEY_Q", stage)
            return DEAD

        if kind == "FAM_KEY_Q":
            if b == ord('"'):
                return ("FAM_KEY_1", state[1])
            return DEAD

        if kind == "FAM_KEY_1":
            stage = state[1]
            if b == ord("w") and stage == 0:
                return ("LIT", b'hen":"', 0, ("TRIE_ENUM", "when", 0, ("FAM_OPT", 1, None)))
            if b == ord("e") and stage < 2:
                return ("LIT", b'xt":"', 0, ("EXT", 0, ("FAM_OPT", 2, None)))
            if b == ord("f") and self.has_folders:
                return ("LIT", b'older_slot":"', 0, ("DSLOT", 0, ("LIT", b"}}\n", 0, DONE)))
            if b == ord("n"):
                return (
                    "LIT",
                    b'ew_folder":"',
                    0,
                    ("NEW_FOLDER", 0, 0, 0, ("LIT", b"}}\n", 0, DONE)),
                )
            return DEAD

        if kind == "FLAG_OPT":
            if b == ord("}"):
                return ("LIT", b"}\n", 0, DONE)
            if b == ord('"') and self.has_folders:
                return ("LIT", b'folder_slot":"', 0, ("DSLOT", 0, ("LIT", b"}}\n", 0, DONE)))
            return DEAD

        if kind == "SORT_OPT":
            stage = state[1]
            has_prev = state[2]
            if b == ord("}"):
                return ("LIT", b"}\n", 0, DONE)
            if has_prev == 0 and b == ord('"') and stage < 6:
                return ("SORT_KEY", stage)
            if has_prev == 1 and b == ord(",") and stage < 6:
                return ("SORT_KEY_Q", stage)
            return DEAD

        if kind == "SORT_KEY_Q":
            if b == ord('"'):
                return ("SORT_KEY", state[1])
            return DEAD

        if kind == "SORT_KEY":
            stage = state[1]
            if b == ord("m") and stage == 0:
                return (
                    "LIT",
                    b'ode":"',
                    0,
                    ("TRIE_ENUM", "sort_mode", 0, ("SORT_OPT", 1, 1)),
                )
            if b == ord("f") and stage <= 1 and self.has_folders:
                return ("LIT", b'older_slot":"', 0, ("DSLOT", 0, ("SORT_OPT", 2, 1)))
            if b == ord("g") and stage <= 2:
                return ("LIT", b'roup_events":true', 0, ("SORT_OPT", 3, 1))
            if b == ord("t") and stage <= 3:
                return ("LIT", b'op_level_only":true', 0, ("SORT_OPT", 4, 1))
            if b == ord("s") and stage <= 4:
                return ("LIT", b'plit_raw":true', 0, ("SORT_OPT", 5, 1))
            if b == ord("b") and stage <= 5:
                return ("LIT", b'y_camera":true', 0, ("SORT_OPT", 6, 1))
            return DEAD

        return DEAD

    def _step_token(self, state: State, token_id: int) -> State:
        if state == DONE:
            return DONE if token_id == self.eos_id else DEAD
        if token_id >= len(self.token_bytes):
            return DEAD
        raw = self.token_bytes[token_id]
        if not raw:
            return DEAD
        cur = state
        for b in raw:
            cur = self._step_byte(cur, b)
            if cur == DEAD:
                return DEAD
        return cur

    def allowed_tokens_and_transitions(
        self, state: State
    ) -> tuple[list[int], dict[int, State]]:
        cached = self._mask_cache.get(state)
        if cached is not None:
            return cached
        is_static = (
            isinstance(state, tuple)
            and state[0] in ("FREE", "EXT", "TAG", "STEM", "NEW_FOLDER", "TRIE_ENUM")
            and not (state[0] == "TRIE_ENUM" and state[1] == "sort_mode" and self.has_folders)
        )
        skey = (self.max_year, state)
        if is_static and skey in _STATIC_STATE_CACHE:
            res = _STATIC_STATE_CACHE[skey]
            self._mask_cache[state] = res
            return res
        allowed: list[int] = []
        transitions: dict[int, State] = {}
        if state == DONE:
            allowed.append(self.eos_id)
            transitions[self.eos_id] = DONE
        else:
            for tid in range(len(self.token_bytes)):
                nxt = self._step_token(state, tid)
                if nxt != DEAD:
                    allowed.append(tid)
                    transitions[tid] = nxt
        res = (allowed, transitions)
        if len(self._mask_cache) < 32768:
            self._mask_cache[state] = res
        if is_static and len(_STATIC_STATE_CACHE) < 32768:
            _STATIC_STATE_CACHE[skey] = res
        return res


def _select_force_close_tokens(
    state: State,
    allowed: list[int],
    transitions: dict[int, State],
    has_folders: bool,
    token_bytes: Sequence[bytes],
) -> list[int]:
    if not isinstance(state, tuple):
        return []
    kind = state[0]
    if kind == "LIT":
        best_len = max(len(token_bytes[tid]) for tid in allowed if tid < len(token_bytes))
        return [tid for tid in allowed if tid < len(token_bytes) and len(token_bytes[tid]) == best_len]
    if kind in ("FREE", "NEW_FOLDER", "STEM", "TAG", "EXT"):
        skip_kinds = ("SEARCH_KEY_Q", "SEARCH_KEY_1", "FAM_KEY_Q", "FAM_KEY_1", "SORT_KEY_Q", "SORT_KEY")
        exits = [
            tid
            for tid in allowed
            if isinstance(transitions[tid], tuple)
            and transitions[tid][0] != kind
            and transitions[tid][0] not in skip_kinds
            and not (
                transitions[tid][0] == "LIT"
                and transitions[tid][1] in (b'hen":"', b'xt":"')
            )
        ]
        if exits:
            return exits
        if kind == "FREE":
            return [
                tid
                for tid in allowed
                if isinstance(transitions[tid], tuple)
                and transitions[tid][0] == "FREE"
                and transitions[tid][2] == 1
                and transitions[tid][3] == 0
                and transitions[tid][4] == 0
            ]
        if kind == "NEW_FOLDER":
            return [
                tid
                for tid in allowed
                if isinstance(transitions[tid], tuple)
                and transitions[tid][0] == "NEW_FOLDER"
                and transitions[tid][1] >= 1
                and transitions[tid][3] not in (ord("."), ord(" "))
            ]
        if kind == "STEM":
            return [
                tid
                for tid in allowed
                if isinstance(transitions[tid], tuple)
                and transitions[tid][0] == "STEM"
                and transitions[tid][1] >= 1
                and transitions[tid][2] not in (ord("."), ord(" "))
            ]
        return [
            tid
            for tid in allowed
            if isinstance(transitions[tid], tuple)
            and transitions[tid][0] == kind
            and transitions[tid][1] >= 1
        ]
    if kind in ("SEARCH_OPT", "SORT_OPT", "FLAG_OPT"):
        return [
            tid
            for tid in allowed
            if transitions[tid] == DONE
            or (isinstance(transitions[tid], tuple) and transitions[tid][0] == "LIT" and transitions[tid][1] == b"}\n")
        ]
    if kind in ("FAM_OPT", "FAM_KEY_Q", "FAM_KEY_1", "DEST_AFTER_Q", "DEST_KEY_OPEN", "DEST_KEY_CHOOSE"):
        target_lit = b'older_slot":"' if has_folders else b'ew_folder":"'
        target_kind = "DSLOT" if has_folders else "NEW_FOLDER"
        direct = [
            tid
            for tid in allowed
            if transitions[tid] == DONE
            or (
                isinstance(transitions[tid], tuple)
                and (
                    transitions[tid][0] == target_kind
                    or (transitions[tid][0] == "LIT" and transitions[tid][1] in (target_lit, b"}}\n"))
                )
            )
        ]
        if direct:
            return direct
        return [
            tid
            for tid in allowed
            if isinstance(transitions[tid], tuple)
            and transitions[tid][0] in ("FAM_KEY_Q", "FAM_KEY_1", "DEST_KEY_OPEN", "DEST_KEY_CHOOSE")
        ]
    return []


def decode_constrained_v2(
    model: SlotPointerDecoderV2,
    tokenizer: BrainBpeTokenizer,
    prompt_ids: list[int],
    copy_prefix_len: int,
    *,
    file_slots: Sequence[str],
    folder_slots: Sequence[str],
    max_year: int = 2026,
    max_new_tokens: int = 44,
    return_step0_logits: bool = False,
) -> dict[str, object]:
    fsm = BrainActionFsmV2(
        tokenizer,
        file_slots=file_slots,
        folder_slots=folder_slots,
        max_year=max_year,
    )
    state = fsm.initial_state()
    prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

    generated: list[int] = []
    tool_step_probs: list[float] = []
    step0_top: list[tuple[int, float]] = []

    max_new = min(80, max(16, model.cfg.max_seq_len - len(prompt_ids)))
    with torch.no_grad():
        log_probs, cache = model.prefill(prompt_tensor, copy_prefix_len)
        for step in range(max_new):
            lp_vec = log_probs[0]
            if step == 0 and return_step0_logits:
                top_vals, top_idx = torch.topk(lp_vec, k=8)
                step0_top = [
                    (int(i.item()), round(float(v.item()), 6))
                    for i, v in zip(top_idx, top_vals)
                ]

            allowed, transitions = fsm.allowed_tokens_and_transitions(state)
            if not allowed:
                break
            active_allowed = allowed
            if step + 18 >= max_new:
                closing = _select_force_close_tokens(
                    state, allowed, transitions, fsm.has_folders, fsm.token_bytes
                )
                if closing:
                    active_allowed = closing
            allowed_t = torch.tensor(active_allowed, dtype=torch.long)
            sub_lp = lp_vec[allowed_t]
            sub_probs = torch.softmax(sub_lp, dim=-1)
            best_pos = int(torch.argmax(sub_lp).item())
            chosen_tid = active_allowed[best_pos]
            chosen_prob = float(sub_probs[best_pos].item())
            next_state = transitions[chosen_tid]

            in_tool_span = (
                (isinstance(state, tuple) and state[0] == "TOOL")
                or (isinstance(next_state, tuple) and next_state[0] == "TOOL")
            )
            if in_tool_span and len(allowed) > 1:
                tool_step_probs.append(max(chosen_prob, 1e-6))

            if chosen_tid == tokenizer.eos_id:
                break
            generated.append(chosen_tid)
            state = next_state
            if state == DONE:
                break
            next_in = torch.tensor([[chosen_tid]], dtype=torch.long)
            log_probs, cache = model.decode_step(next_in, cache)

    raw_text = tokenizer.decode(generated, skip_special=True).strip()
    parsed = json.loads(raw_text)
    if tool_step_probs:
        tool_conf = math.exp(
            sum(math.log(p) for p in tool_step_probs) / len(tool_step_probs)
        )
    else:
        tool_conf = 1.0

    out: dict[str, object] = {
        "raw_json": raw_text,
        "parsed": parsed,
        "tool_confidence": round(tool_conf, 6),
        "generated_ids": generated,
    }
    if return_step0_logits:
        out["step0_top8"] = step0_top
    return out
