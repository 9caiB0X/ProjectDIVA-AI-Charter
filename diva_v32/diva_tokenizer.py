"""DIVA <-> Mapperatorinator-v32 lossless token codec (zero vocab resizing).

Reuses OliBomby/Mapperatorinator-v32's pretrained Tokenizer vocabulary directly:
- Prefix (input-only vocab, masked from loss):
    [GAMEMODE(3), DIFFICULTY(6/9/12), MAPPER(7600/7601/7602 for T0/T1/T2),
     SONG_LENGTH(dur//10s), SONG_POSITION(0..100%), context_sos[MAP]]
- Per-note triplet (output vocab, sorted by (hit_ms, btn_id)):
    TIME_SHIFT(0..1637)  -> 10 ms/step inside the 16.376 s audio window
    COLUMN(0..11)        -> 12 DIVA button types (Tri/Cir/Cro/Squ Tap & Hold, Slide L/R, Chain L/R)
    POS(0..575)          -> 32x18 screen grid (15,000 DIVA units/cell over 480,000x270,000)
- Suffix:
    [context_eos[MAP], EOS]
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from osuT5.event import ContextType, Event, EventType
from osuT5.tokenizer import Tokenizer


# Audio window geometry matching OliBomby/Mapperatorinator-v32
V32_SR = 16000
V32_HOP = 128
V32_SRC_SEQ_LEN = 2048
V32_WIN_SAMPLES = (V32_SRC_SEQ_LEN - 1) * V32_HOP   # 262,016 samples = 16.376 s
V32_WIN_MS = V32_WIN_SAMPLES * 1000.0 / V32_SR      # 16376.0 ms
V32_MAX_T_STEP = 1637                               # 0 .. 16370 ms (10 ms/step)

# Screen coordinate grid (480,000 x 270,000 -> 32 x 18 = 576 cells <= V32's 957 POS tokens)
POS_NX = 32
POS_NY = 18
POS_STEP = 15_000

# DIVA DSC target_type <-> compact 0..11 button ID
DSC_TYPE_TO_BTN: dict[int, int] = {
    0: 0,   # Triangle Tap
    1: 1,   # Circle Tap
    2: 2,   # Cross Tap
    3: 3,   # Square Tap
    4: 4,   # Triangle Hold
    5: 5,   # Circle Hold
    6: 6,   # Cross Hold
    7: 7,   # Square Hold
    12: 8,  # Slide Left
    13: 9,  # Slide Right
    15: 10, # Chain Slide Left
    16: 11, # Chain Slide Right
    23: 10, # Chain Slide Left (alt)
    24: 11, # Chain Slide Right (alt)
}

BTN_TO_DSC_TYPE: dict[int, int] = {
    0: 0,
    1: 1,
    2: 2,
    3: 3,
    4: 4,
    5: 5,
    6: 6,
    7: 7,
    8: 12,
    9: 13,
    10: 12,  # export chain-start as clean SlideL (or chain rail)
    11: 13,  # export chain-start as clean SlideR
}

BTN_INFO: dict[int, tuple[int, str, str, bool]] = {
    # btn_id -> (lane_for_osu_to_diva, symbol, name, is_hold)
    0: (1, "△", "Triangle", False),
    1: (3, "○", "Circle", False),
    2: (2, "×", "Cross", False),
    3: (0, "□", "Square", False),
    4: (1, "△", "TriangleHold", True),
    5: (3, "○", "CircleHold", True),
    6: (2, "×", "CrossHold", True),
    7: (0, "□", "SquareHold", True),
    8: (0, "←", "SlideL", False),
    9: (3, "→", "SlideR", False),
    10: (0, "←", "SlideL", False),
    11: (3, "→", "SlideR", False),
}

DIFF_TO_V32: dict[str, int] = {"hard": 6, "extreme": 9, "ex_extreme": 12}
TIER_TO_MAPPER_ID: dict[str, int] = {"T0": 7600, "T1": 7601, "T2": 7602}


@dataclass
class DivaEvent:
    hit_ms: int
    btn_id: int
    pos_x: int
    pos_y: int


def encode_pos(pos_x: int, pos_y: int) -> int:
    gx = max(0, min(POS_NX - 1, int(round(pos_x / POS_STEP))))
    gy = max(0, min(POS_NY - 1, int(round(pos_y / POS_STEP))))
    return gy * POS_NX + gx


def decode_pos(pos_idx: int) -> tuple[int, int]:
    pos_idx = max(0, min(POS_NX * POS_NY - 1, int(pos_idx)))
    gy, gx = divmod(pos_idx, POS_NX)
    x = max(40_000, min(440_000, gx * POS_STEP))
    y = max(40_000, min(230_000, gy * POS_STEP))
    return x, y


class DivaV32Codec:
    """Thin wrapper around V32's Tokenizer for fast DIVA encoding/decoding."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.sos_id = tok.sos_id
        self.eos_id = tok.eos_id
        self.pad_id = tok.pad_id
        self.map_sos = tok.context_sos[ContextType.MAP]
        self.map_eos = tok.context_eos[ContextType.MAP]

        # Precompute token IDs for O(1) encode/decode
        self.t_start = tok.encode(Event(EventType.TIME_SHIFT, 0))
        self.t_end = tok.encode(Event(EventType.TIME_SHIFT, V32_MAX_T_STEP))
        self.col_start = tok.encode(Event(EventType.MANIA_COLUMN, 0))
        self.col_end = tok.encode(Event(EventType.MANIA_COLUMN, 11))
        self.pos_start = tok.encode(Event(EventType.POS, 0))
        self.pos_end = tok.encode(Event(EventType.POS, POS_NX * POS_NY - 1))

    def encode_prefix(
        self,
        *,
        diff: str,
        tier: str,
        song_dur_s: float,
        win_start_s: float,
    ) -> list[int]:
        dur_tok = max(0, min(60, int(round(song_dur_s / 10.0))))
        pos_pct = max(0, min(100, int(round(100.0 * win_start_s / max(song_dur_s, 1.0)))))
        return [
            self.tok.encode(Event(EventType.GAMEMODE, 3)),
            self.tok.encode(Event(EventType.DIFFICULTY, DIFF_TO_V32.get(diff, 9))),
            self.tok.encode(Event(EventType.MAPPER, TIER_TO_MAPPER_ID.get(tier, 7600))),
            self.tok.encode(Event(EventType.SONG_LENGTH, dur_tok)),
            self.tok.encode(Event(EventType.SONG_POSITION, pos_pct)),
            self.map_sos,
        ]

    def encode_notes(self, notes: list[tuple[int, int, int, int]], win_start_ms: float) -> list[int]:
        """Encode notes [(hit_ms, btn_id, pos_x, pos_y), ...] relative to win_start_ms."""
        ids: list[int] = []
        for hit_ms, btn_id, pos_x, pos_y in notes:
            t_step = int(round((hit_ms - win_start_ms) / 10.0))
            if t_step < 0 or t_step > V32_MAX_T_STEP:
                continue
            if btn_id < 0 or btn_id > 11:
                continue
            ids.append(self.t_start + t_step)
            ids.append(self.col_start + btn_id)
            ids.append(self.pos_start + encode_pos(pos_x, pos_y))
        return ids

    def decode_tokens(self, token_ids: list[int], win_start_ms: float) -> list[DivaEvent]:
        """Robust state-machine decoder from generated token IDs to DivaEvent list."""
        events: list[DivaEvent] = []
        cur_t: int | None = None
        cur_btn: int | None = None

        for tid in token_ids:
            if tid == self.eos_id or tid == self.map_eos:
                break
            if self.t_start <= tid <= self.t_end:
                cur_t = tid - self.t_start
                cur_btn = None
            elif self.col_start <= tid <= self.col_end:
                if cur_t is not None:
                    cur_btn = tid - self.col_start
            elif self.pos_start <= tid <= self.pos_end:
                if cur_t is not None and cur_btn is not None:
                    px, py = decode_pos(tid - self.pos_start)
                    hit_ms = max(0, int(round(win_start_ms + cur_t * 10.0)))
                    events.append(DivaEvent(hit_ms=hit_ms, btn_id=cur_btn, pos_x=px, pos_y=py))
                    # Keep cur_t? No, each note emits its own TIME_SHIFT so reset cur_btn only
                    cur_btn = None
        events.sort(key=lambda e: (e.hit_ms, e.btn_id))
        return events

    def valid_output_token_mask(self, vocab_size: int) -> list[bool]:
        """Allowed output tokens during constrained generation."""
        mask = [False] * vocab_size
        mask[self.eos_id] = True
        mask[self.map_eos] = True
        for i in range(self.t_start, self.t_end + 1):
            mask[i] = True
        for i in range(self.col_start, self.col_end + 1):
            mask[i] = True
        for i in range(self.pos_start, self.pos_end + 1):
            mask[i] = True
        return mask
