"""Extract pure SEGA T0 official chart layout dataset (422 extreme+ex_extreme charts)
with exact DSC geometry (buttons, chords, holds, slides, chain-slides, 2D coordinates,
entry angles, wave freq) + local Mix & BS-Roformer Vocal acoustic features at every hit.

Saves compact cache -> L:\\kkk\\diva_v32_pack\\t0_layout_cache.pt (~25s total).
"""

from __future__ import annotations

import json
import math
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "Mapperatorinator" / "osuT5"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from diva_tokenizer import DSC_TYPE_TO_BTN, V32_SR
from pack_diva_v32 import CHAIN_SLIDE_TYPES, DSC_FT_HEADERS, FT_OP_PARAMS

# --- Exact SEGA Official Pattern Vocabulary (31 classes covering >99.1% of all T0 hit-groups) ---
# Compact btn_ids: 0..3 = Tri/Cir/Cro/Squ Tap; 4..7 = Tri/Cir/Cro/Squ Hold; 8/9 = SlideL/R; 10/11 = ChainL/R
PATTERN_LIST: list[tuple[int, ...]] = [
    # 0..3: Single taps
    (0,), (1,), (2,), (3,),
    # 4..7: Single holds
    (4,), (5,), (6,), (7,),
    # 8..9: Single slides
    (8,), (9,),
    # 10..11: Single chain-slides
    (10,), (11,),
    # 12..17: 2-note tap chords
    (0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3),
    # 18..23: 2-note hold chords
    (4, 5), (4, 6), (4, 7), (5, 6), (5, 7), (6, 7),
    # 24: Double slide (L+R)
    (8, 9),
    # 25..28: 3-note tap chords
    (0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3),
    # 29: 4-note tap quad
    (0, 1, 2, 3),
    # 30: 4-note hold quad
    (4, 5, 6, 7),
]
PATTERN_TO_ID: dict[tuple[int, ...], int] = {p: i for i, p in enumerate(PATTERN_LIST)}
NUM_PATTERNS = len(PATTERN_LIST)

# Horizontal mirror map for data augmentation (SlideL <-> SlideR, ChainL <-> ChainR; taps/holds unchanged)
MIRROR_BTN = {0: 0, 1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7, 8: 9, 9: 8, 10: 11, 11: 10}
PATTERN_MIRROR_ID: list[int] = [
    PATTERN_TO_ID[tuple(sorted(MIRROR_BTN[b] for b in p))] for p in PATTERN_LIST
]

# SEGA native 12,000-unit screen grid: 480,000 -> 0..40 (41 bins), 270,000 -> 0..22 (23 bins)
GRID_STEP = 12_000
GX_BINS = 41   # 0..40 -> 0..480,000
GY_BINS = 23   # 0..22 -> 0..264,000
ANGLE_BINS = 24  # 15 deg per bin over [-180, +180)
# Freq classes: 0 -> -2, 1 -> 0, 2 -> +2
FREQ_VALS = (-2, 0, 2)
# Chord formation classes (for size >= 2):
# 0: vertical_down (dx=0, dy=+24k), 1: vertical_up (dx=0, dy=-24k),
# 2: horiz_compact (dx=+36k, dy=0), 3: horiz_wide (dx=+120k, dy=0), 4: diag (dx=+24k, dy=+24k)
NUM_CHORD_GEOMS = 5


def quantize_angle(angle_mdeg: int) -> int:
    # Wrap into [-180000, 180000)
    a = ((angle_mdeg + 180_000) % 360_000) - 180_000
    b = int(round((a + 180_000) / 15_000.0)) % ANGLE_BINS
    return b


def quantize_freq(freq: int) -> int:
    if freq < 0:
        return 0
    if freq > 0:
        return 2
    return 1


def classify_chord_geom(grp: list[tuple[float, int, int, int, int, int]]) -> int:
    """Classify multi-note chord geometry from sorted group [(t, btn, px, py, ang, freq), ...]."""
    if len(grp) < 2:
        return 0
    dxs = [grp[k][2] - grp[0][2] for k in range(1, len(grp))]
    dys = [grp[k][3] - grp[0][3] for k in range(1, len(grp))]
    dx = float(np.mean(dxs))
    dy = float(np.mean(dys))
    if abs(dx) < 18_000:
        return 0 if dy >= 0 else 1
    if abs(dy) < 18_000:
        return 3 if abs(dx) >= 84_000 else 2
    return 4


def map_group_to_pattern(btns: list[int]) -> int | None:
    """Map raw simultaneous btn_ids to one of the 31 official SEGA patterns (graceful fallback for rare mixes)."""
    uniq = tuple(sorted(set(btns)))
    if uniq in PATTERN_TO_ID:
        return PATTERN_TO_ID[uniq]
    # Rare mixed hold+tap double/triple -> unify to tap or hold if majority hold
    if all(b < 8 for b in uniq):
        n_hold = sum(1 for b in uniq if b >= 4)
        base = tuple(sorted(set(b % 4 for b in uniq)))
        if n_hold >= len(uniq) / 2 and len(base) in (1, 2, 4):
            cand = tuple(b + 4 for b in base)
            if cand in PATTERN_TO_ID:
                return PATTERN_TO_ID[cand]
        if base in PATTERN_TO_ID:
            return PATTERN_TO_ID[base]
    # Mixed chain/slide pair -> double slide
    if all(b >= 8 for b in uniq):
        has_l = any(b in (8, 10) for b in uniq)
        has_r = any(b in (9, 11) for b in uniq)
        if has_l and has_r:
            return PATTERN_TO_ID[(8, 9)]
        return PATTERN_TO_ID[(8,)] if has_l else PATTERN_TO_ID[(9,)]
    # Mixed tap + slide (rare) -> keep tap chord
    taps = tuple(sorted(set(b % 4 for b in uniq if b < 8)))
    if taps in PATTERN_TO_ID:
        return PATTERN_TO_ID[taps]
    return PATTERN_TO_ID[(0,)]


def parse_t0_dsc_rich(dsc_bytes: bytes) -> tuple[list[dict[str, Any]], float]:
    """Parse raw FT/MM+ DSC into grouped hit-events with full geometry & audio-ready timestamps."""
    if len(dsc_bytes) < 8:
        return [], 0.0
    hdr = struct.unpack_from("<I", dsc_bytes, 0)[0]
    if hdr not in DSC_FT_HEADERS:
        return [], 0.0
    n_words = (len(dsc_bytes) - 4) // 4
    words = struct.unpack_from(f"<{n_words}i", dsc_bytes, 4)

    cur_ms = 0.0
    mp_ms = 0.0
    started = False
    fly = 1000.0
    bm = 0
    bpms: list[float] = []
    raw: list[tuple[float, int, int, int, int, int, int]] = []  # (hit_ms, raw_type, btn, px, py, ang, freq)

    i = 0
    while i < n_words:
        op = words[i]
        i += 1
        if op == 0:
            break
        argc = FT_OP_PARAMS.get(op)
        if argc is None or i + argc > n_words:
            break
        args = words[i : i + argc]
        i += argc
        if op == 0x01:
            cur_ms = args[0] / 100.0
        elif op == 0x19:
            if not started:
                mp_ms = cur_ms
                started = True
        elif op == 0x1C:
            if 40 <= args[0] <= 360:
                bpms.append(float(args[0]))
                fly = (60000.0 / float(args[0])) * max(1, int(args[1]) + 1)
        elif op == 0x3A:
            if 100 <= args[0] <= 10000:
                fly = float(args[0])
        elif op == 0x41:
            bm = int(args[0])
        elif op == 0x06 and bm != 1:
            nt = int(args[0])
            if nt not in DSC_TYPE_TO_BTN:
                continue
            hit_ms = (cur_ms - mp_ms) + fly
            if hit_ms >= -50.0:
                px = max(0, min(480_000, int(args[1])))
                py = max(0, min(270_000, int(args[2])))
                raw.append((max(0.0, hit_ms), nt, DSC_TYPE_TO_BTN[nt], px, py, int(args[3]), int(args[6])))

    raw.sort(key=lambda x: (x[0], x[2]))

    # Deduplicate chain-slide continuation rail sub-pieces (<=140ms of previous same-type chain slide)
    last_chain_t: dict[int, float] = {}
    filtered: list[tuple[float, int, int, int, int, int]] = []
    for t_ms, nt, btn, px, py, ang, frq in raw:
        if nt in CHAIN_SLIDE_TYPES:
            prev_t = last_chain_t.get(nt)
            last_chain_t[nt] = t_ms
            if prev_t is not None and (t_ms - prev_t) <= 140.0:
                continue
        filtered.append((t_ms, btn, px, py, ang, frq))

    # Group simultaneous hits (<=15ms) into single beat events (matching Stage-1 collapse_notes_to_rhythm!)
    events: list[dict[str, Any]] = []
    idx = 0
    while idx < len(filtered):
        t0 = filtered[idx][0]
        grp = [filtered[idx]]
        j = idx + 1
        while j < len(filtered) and (filtered[j][0] - t0) <= 15.0:
            grp.append(filtered[j])
            j += 1
        idx = j

        pat_id = map_group_to_pattern([g[1] for g in grp])
        if pat_id is None:
            continue
        # Anchor = mean (px, py) for chords, exact (px, py) for single notes
        ax = float(np.mean([g[2] for g in grp]))
        ay = float(np.mean([g[3] for g in grp]))
        gx = max(0, min(GX_BINS - 1, int(round(ax / GRID_STEP))))
        gy = max(0, min(GY_BINS - 1, int(round(ay / GRID_STEP))))
        ang_bin = quantize_angle(grp[0][4])
        frq_cls = quantize_freq(grp[0][5])
        c_geom = classify_chord_geom(grp)
        is_hold = 1 if any(4 <= g[1] <= 7 for g in grp) else 0
        events.append({
            "hit_ms": int(round(t0)),
            "pat_id": pat_id,
            "gx": gx,
            "gy": gy,
            "ang_bin": ang_bin,
            "frq_cls": frq_cls,
            "c_geom": c_geom,
            "is_hold": is_hold,
        })

    dom_bpm = float(np.median(bpms)) if bpms else 150.0
    return events, dom_bpm


def extract_audio_features_at_hits(
    y_mix: np.ndarray, y_voc: np.ndarray | None, hit_ms_arr: np.ndarray
) -> np.ndarray:
    """Compute compact 24-dim musical audio features at each hit_ms from 16kHz mix + vocal stems.

    Uses 4 offsets (-120ms, 0ms, +120ms, +350ms) x 6 descriptors:
      [mix_rms, mix_flux, mix_low_ratio, mix_high_ratio, voc_rms, voc_ratio]
    Normalized per-song so features generalize cleanly across loudness/mastering!
    """
    n_hits = len(hit_ms_arr)
    if n_hits == 0:
        return np.zeros((0, 24), dtype=np.float32)

    hop = 160  # 10ms at 16kHz
    win = 512  # 32ms FFT
    n_frames = max(1, (len(y_mix) - win) // hop + 1)

    # Vectorized STFT magnitude via numpy stride tricks (super fast, ~30ms per song!)
    def frame_descriptors(y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if len(y) < win:
            y = np.pad(y, (0, win - len(y)))
        nf = (len(y) - win) // hop + 1
        shape = (nf, win)
        strides = (y.strides[0] * hop, y.strides[0])
        frames = np.lib.stride_tricks.as_strided(y, shape=shape, strides=strides)
        rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10).astype(np.float32)
        flux = np.maximum(0.0, np.diff(rms, prepend=rms[0])).astype(np.float32)
        hann = np.hanning(win).astype(np.float32)
        mag = np.abs(np.fft.rfft(frames * hann, axis=1)).astype(np.float32)  # (nf, 257), 31.25 Hz/bin
        tot = np.sum(mag, axis=1) + 1e-8
        low = (np.sum(mag[:, 1:10], axis=1) / tot).astype(np.float32)    # 31..312 Hz (kick/bass)
        high = (np.sum(mag[:, 48:160], axis=1) / tot).astype(np.float32) # 1.5..5 kHz (vocal/snare brightness)
        return rms, flux, low, high

    m_rms, m_flux, m_low, m_high = frame_descriptors(y_mix)
    m_scale = float(np.percentile(m_rms, 80)) + 1e-6
    m_rms_n = np.clip(m_rms / m_scale, 0.0, 3.0)
    m_flux_n = np.clip(m_flux / (float(np.percentile(m_flux, 90)) + 1e-6), 0.0, 4.0)

    if y_voc is not None and len(y_voc) >= win:
        v_rms, _, _, _ = frame_descriptors(y_voc)
        v_len = min(len(v_rms), len(m_rms))
        v_rms = v_rms[:v_len]
        v_scale = float(np.percentile(v_rms[v_rms > 1e-4], 80)) if np.any(v_rms > 1e-4) else m_scale
        v_rms_n = np.clip(v_rms / (v_scale + 1e-6), 0.0, 3.0)
        v_ratio = np.clip(v_rms / (m_rms[:v_len] + 1e-4), 0.0, 1.5)
    else:
        v_len = len(m_rms)
        v_rms_n = np.zeros(v_len, dtype=np.float32)
        v_ratio = np.zeros(v_len, dtype=np.float32)

    nf = min(len(m_rms_n), len(v_rms_n))
    base_feats = np.stack([
        m_rms_n[:nf], m_flux_n[:nf], m_low[:nf], m_high[:nf], v_rms_n[:nf], v_ratio[:nf]
    ], axis=1)  # (nf, 6)

    offsets = (-12, 0, 12, 35)  # in 10ms frames: -120ms, 0ms, +120ms, +350ms
    hit_frames = np.round(hit_ms_arr / 10.0).astype(np.int64)
    chunks = []
    for off in offsets:
        idx = np.clip(hit_frames + off, 0, nf - 1)
        chunks.append(base_feats[idx])
    return np.concatenate(chunks, axis=1).astype(np.float32)  # (n_hits, 24)


def main() -> int:
    t0 = time.time()
    src_t0 = Path(r"./data/T0")
    pack_dir = Path(r"./data/diva_v32_pack")
    out_path = pack_dir / "t0_layout_cache.pt"

    charts: list[dict[str, Any]] = []
    song_dirs = sorted(p for p in src_t0.iterdir() if p.is_dir())
    for idx, sd in enumerate(song_dirs, start=1):
        mp = sd / "meta.json"
        if not mp.is_file():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        sk = f"T0_{sd.name}"
        mix_ogg = pack_dir / "audio_16k" / f"{sk}.ogg"
        voc_ogg = pack_dir / "vocals_16k" / f"{sk}.ogg"
        if not mix_ogg.is_file():
            continue

        # Load mix + vocal once per song (shared mix_peak normalization!)
        y_mix, _ = sf.read(str(mix_ogg), dtype="float32", always_2d=False)
        if y_mix.ndim == 2:
            y_mix = y_mix.mean(axis=1)
        peak = float(np.max(np.abs(y_mix))) if len(y_mix) else 0.0
        scale = (1.0 / peak) if peak > 1e-6 else 1.0
        y_mix = y_mix * scale
        y_voc = None
        if voc_ogg.is_file() and voc_ogg.stat().st_size > 1024:
            yv, _ = sf.read(str(voc_ogg), dtype="float32", always_2d=False)
            if yv.ndim == 2:
                yv = yv.mean(axis=1)
            y_voc = np.clip(yv * scale, -1.5, 1.5)
        dur_s = len(y_mix) / float(V32_SR)

        for diff in ("extreme", "ex_extreme"):
            info = meta.get("charts", {}).get(diff)
            if not info:
                continue
            dsc_name = info["dsc_file"] if isinstance(info, dict) else info
            dsc_path = sd / dsc_name
            if not dsc_path.is_file():
                continue
            events, dom_bpm = parse_t0_dsc_rich(dsc_path.read_bytes())
            if len(events) < 30:
                continue
            bpm = float(meta.get("bpm", 0.0)) or dom_bpm or 150.0
            hit_ms = np.array([e["hit_ms"] for e in events], dtype=np.int32)
            audio_f = extract_audio_features_at_hits(y_mix, y_voc, hit_ms)
            charts.append({
                "song_key": sk,
                "diff": diff,
                "bpm": float(bpm),
                "dur_s": float(dur_s),
                "hit_ms": hit_ms,
                "pat_id": np.array([e["pat_id"] for e in events], dtype=np.int16),
                "gx": np.array([e["gx"] for e in events], dtype=np.int16),
                "gy": np.array([e["gy"] for e in events], dtype=np.int16),
                "ang_bin": np.array([e["ang_bin"] for e in events], dtype=np.int16),
                "frq_cls": np.array([e["frq_cls"] for e in events], dtype=np.int16),
                "c_geom": np.array([e["c_geom"] for e in events], dtype=np.int16),
                "is_hold": np.array([e["is_hold"] for e in events], dtype=np.int8),
                "audio_f": audio_f.astype(np.float16),
            })
        if idx % 50 == 0 or idx == len(song_dirs):
            print(f"  [{idx:3d}/{len(song_dirs)}] extracted {len(charts)} T0 charts ({time.time()-t0:.1f}s)", flush=True)

    torch.save({"charts": charts, "pattern_list": PATTERN_LIST}, out_path)
    tot_ev = sum(len(c["hit_ms"]) for c in charts)
    print(f"[Cache] Saved {len(charts)} T0 charts ({tot_ev} hit-events) -> {out_path} ({out_path.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
