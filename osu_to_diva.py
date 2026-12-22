"""Convert 4K osu!mania (.osu / .osz) charts (e.g. MuG Diffusion output) into
Project DIVA Mega Mix+ / Comfy Studio binary .dsc scripts with strict BPM locking,
dynamic subdivision pruning, 1/16 grid quantization, stream merging / alternation,
and a human-readable timeline preview.
"""

from __future__ import annotations

import argparse
import json
import struct
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

# Project DIVA Future Tone / Mega Mix+ binary .dsc constants (verified against Comfy Studio & local .dsc)
DSC_HEADER_FT = 0x15122517
DSC_TICKS_PER_MS = 100  # 1/100,000 sec per tick = 100 ticks per millisecond

OP_END = 0x00
OP_TIME = 0x01
OP_TARGET = 0x06
OP_MUSIC_PLAY = 0x19
OP_BAR_TIME_SET = 0x1C
OP_TARGET_FLYING_TIME = 0x3A

# DIVA FT target coordinate space is 480000 x 270000 (center = 240000, 135000).
# In Comfy Studio's 1920x1080 editor viewport, (240000, 135000) maps to (960, 540).
DIVA_SCREEN_WIDTH = 480_000
DIVA_SCREEN_HEIGHT = 270_000
DEFAULT_CENTER_X = 240_000
DEFAULT_CENTER_Y = 135_000
DEFAULT_LANE_X = (165_000, 215_000, 265_000, 315_000)

DEFAULT_ANGLE = 0
DEFAULT_DISTANCE = 120_000
DEFAULT_AMPLITUDE = 500
DEFAULT_FREQUENCY = 2
DEFAULT_FLYING_TIME_MS = 500

# Playability optimization defaults
DEFAULT_CHORD_WINDOW_MS = 25
DEFAULT_SUBDIVISION = 4  # 4 = 1/16 note per beat; 2 = 1/8 note per beat
DEFAULT_QUANTIZE_TOL_MS = 35.0
DEFAULT_MIN_HOLD_MS = 250
DEFAULT_BPM_RANGE = (85.0, 195.0)
ALTERNATE_STREAK_TRIGGER = 4

# 4K osu!mania lane mapping:
# lane 0 (x=64)  -> Square (□ / 3), Hold -> 7
# lane 1 (x=192) -> Triangle (△ / 0), Hold -> 4
# lane 2 (x=320) -> Cross (× / 2), Hold -> 6
# lane 3 (x=448) -> Circle (○ / 1), Hold -> 5
LANE_TO_DIVA = {
    0: {"tap_type": 3, "hold_type": 7, "symbol": "□", "name": "Square"},
    1: {"tap_type": 0, "hold_type": 4, "symbol": "△", "name": "Triangle"},
    2: {"tap_type": 2, "hold_type": 6, "symbol": "×", "name": "Cross"},
    3: {"tap_type": 1, "hold_type": 5, "symbol": "○", "name": "Circle"},
}
# Clockwise PlayStation face-button rotation: △ -> ○ -> × -> □
DIVA_COLOR_CYCLE = (1, 3, 2, 0)
# Ergonomic two-button alternation pairs: ○ <-> □ and △ <-> ×
ALTERNATE_PAIR = {3: 0, 0: 3, 1: 2, 2: 1}
CHORD_PRIORITY = {1: 0, 2: 1, 0: 2, 3: 3}


@dataclass(frozen=True)
class TimingPoint:
    offset_ms: float
    beat_length_ms: float
    meter: int

    @property
    def bpm(self) -> float:
        return 60000.0 / self.beat_length_ms if self.beat_length_ms > 0 else 120.0


@dataclass(frozen=True)
class OsuNote:
    lane: int
    start_ms: int
    end_ms: int
    is_hold: bool
    raw_x: int
    raw_type: int
    raw_y: int = 192
    hitsound: int = 0
    new_combo: bool = False

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms) if self.is_hold else 0


@dataclass(frozen=True)
class DivaNote:
    hit_ms: int
    hit_ticks: int
    spawn_ticks: int
    lane: int
    orig_lane: int
    button_type: int
    button_symbol: str
    button_name: str
    is_hold: bool
    hold_end_ms: int | None
    hold_duration_ms: int
    short_hold_degraded: bool
    chord_size: int
    gap_prev_ms: int | None
    stream_merged: bool
    quantize_delta_ms: int
    phrase_tag: str
    bar_beat: str
    pos_x: int
    pos_y: int
    angle: int
    distance: int
    amplitude: int
    frequency: int


@dataclass
class ParsedBeatmap:
    title: str
    artist: str
    creator: str
    version: str
    circle_size: float
    timing_points: list[TimingPoint]
    notes: list[OsuNote]
    mode: int = 3  # 0=std, 1=taiko, 2=catch, 3=mania
    slider_multiplier: float = 1.4


@dataclass(frozen=True)
class TempoAnalysis:
    raw_bpm: float | None
    final_bpm: float
    grid_offset_ms: float
    global_shift_ms: float
    source_label: str
    audio_path: Path | None = None


def fold_bpm_into_range(bpm: float, bpm_min: float, bpm_max: float) -> float:
    """Fold BPM by powers of 2 into [bpm_min, bpm_max] to avoid half/double/4x tempo lock."""
    if bpm <= 0 or bpm_min <= 0 or bpm_max <= bpm_min:
        return round(bpm, 1)
    adjusted = float(bpm)
    while adjusted > bpm_max:
        adjusted /= 2.0
    while adjusted < bpm_min:
        adjusted *= 2.0
    return round(adjusted, 1)


@dataclass
class AudioReference:
    """Multi-feature audio onset reference for BPM fit, global auto-align, and safe ghost pruning."""

    strict_onsets_ms: object  # np.ndarray (strong backtracked peaks for BPM & auto-align)
    sensitive_onsets_ms: object  # np.ndarray (sensitive peak+backtracked + vocal chroma flux)
    max_norm_env: object  # np.ndarray (frame-wise max normalized onset envelope across stems)
    sr: int
    hop_length: int

    def __len__(self) -> int:
        return int(len(self.strict_onsets_ms))


def _detect_backtracked_onsets_ms(audio_path: Path, sr: int = 22050, hop_length: int = 128):
    """Return (y, sr, oenv, strict_backtracked_onsets_ms) for a single audio file."""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)
    onsets_ms = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop_length,
        backtrack=True,
        units="time",
    ) * 1000.0
    return y, sr, oenv, onsets_ms


def _detect_sensitive_onsets_ms(oenv, sr: int, hop_length: int, delta: float):
    import librosa
    import numpy as np

    pk = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop_length,
        delta=delta,
        pre_max=2,
        post_max=2,
        pre_avg=6,
        post_avg=6,
        wait=1,
        backtrack=False,
        units="time",
    ) * 1000.0
    bt = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop_length,
        delta=delta,
        pre_max=2,
        post_max=2,
        pre_avg=6,
        post_avg=6,
        wait=1,
        backtrack=True,
        units="time",
    ) * 1000.0
    return np.concatenate([pk, bt])


def collect_reference_onsets_ms(audio_path: Path) -> AudioReference:
    """Collect strict + sensitive + vocal chroma-flux onset features from audio_path (+ sibling stem)."""
    import librosa
    import numpy as np

    sr, hop_length = 22050, 128
    paths = [audio_path]
    parent = audio_path.parent
    low = audio_path.name.lower()
    if low == "inst_raw.wav":
        for sib in ("vocals_raw.wav", "vocals_clean.wav"):
            cand = parent / sib
            if cand.is_file():
                paths.append(cand)
                break
    elif "vocal" in low:
        inst_cand = parent / "inst_raw.wav"
        if inst_cand.is_file():
            paths.append(inst_cand)

    strict_arrays = []
    sens_arrays = []
    norm_envs = []

    for p in paths:
        y, sr, oenv, strict_ms = _detect_backtracked_onsets_ms(p, sr=sr, hop_length=hop_length)
        if strict_ms.size > 0:
            strict_arrays.append(strict_ms)
        sens_ms = _detect_sensitive_onsets_ms(oenv, sr, hop_length, delta=0.03)
        if sens_ms.size > 0:
            sens_arrays.append(sens_ms)

        nz = oenv[oenv > 0]
        scale = float(np.percentile(nz, 90)) if nz.size > 0 else 1.0
        norm_envs.append(oenv / max(scale, 1e-6))

        # Add vocal/harmonic chroma-flux onsets to catch legato vowel/pitch transitions
        if "vocal" in p.name.lower() or len(paths) == 1:
            S = np.abs(librosa.stft(y, n_fft=1024, hop_length=hop_length))
            chroma = librosa.feature.chroma_stft(S=S**2, sr=sr)
            c_flux = np.concatenate([[0.0], np.sum(np.maximum(0.0, np.diff(chroma, axis=1)), axis=0)])
            c_ms = _detect_sensitive_onsets_ms(c_flux, sr, hop_length, delta=0.08)
            if c_ms.size > 0:
                sens_arrays.append(c_ms)

    strict_all = np.sort(np.concatenate(strict_arrays)) if strict_arrays else np.array([], dtype=float)
    sens_all = np.sort(np.concatenate(sens_arrays)) if sens_arrays else strict_all
    if norm_envs:
        min_len = min(len(e) for e in norm_envs)
        max_env = np.max(np.stack([e[:min_len] for e in norm_envs], axis=0), axis=0)
    else:
        max_env = np.array([], dtype=float)

    return AudioReference(
        strict_onsets_ms=strict_all,
        sensitive_onsets_ms=sens_all,
        max_norm_env=max_env,
        sr=sr,
        hop_length=hop_length,
    )


def analyze_audio_tempo_and_offset(
    audio_path: Path,
    *,
    bpm_min: float,
    bpm_max: float,
    ref_onsets_ms=None,
) -> tuple[float, float, float]:
    """Estimate (raw_bpm, calibrated_bpm, auto_offset_ms) using multi-harmonic 1/16 grid verification."""
    import librosa
    import numpy as np

    sr = 22050
    hop_length = 128
    y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
    if y.size == 0:
        raise ValueError(f"Audio file is empty: {audio_path}")

    oenv = librosa.onset.onset_strength(
        y=y,
        sr=sr,
        hop_length=hop_length,
        fmin=30.0,
        fmax=500.0,
        n_mels=24,
    )
    if float(np.max(oenv)) <= 1e-6:
        oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_length)

    p95 = float(np.percentile(oenv, 95))
    thresh = max(1e-6, 0.20 * p95)
    above = np.where(oenv >= thresh)[0]
    first_frame = int(above[0]) if above.size > 0 else 0
    search_end = min(len(oenv), first_frame + int(round(0.10 * sr / hop_length)) + 1)
    if search_end > first_frame:
        first_peak_frame = first_frame + int(np.argmax(oenv[first_frame:search_end]))
    else:
        first_peak_frame = first_frame

    auto_offset_ms = round(float(librosa.frames_to_time(first_peak_frame, sr=sr, hop_length=hop_length)) * 1000.0, 2)

    trimmed_oenv = oenv[first_frame:] if first_frame < len(oenv) - 32 else oenv
    tempo, _ = librosa.beat.beat_track(
        onset_envelope=trimmed_oenv,
        sr=sr,
        hop_length=hop_length,
    )
    raw_bpm = float(np.atleast_1d(tempo)[0])

    # Disambiguate half/double/3:2 sub-harmonic lock (e.g. 120 vs 180 BPM) via 1/16 onset-grid fit
    onsets_for_fit = (
        ref_onsets_ms.strict_onsets_ms
        if isinstance(ref_onsets_ms, AudioReference)
        else ref_onsets_ms
    )
    if onsets_for_fit is None or len(onsets_for_fit) < 20:
        _, _, _, onsets_for_fit = _detect_backtracked_onsets_ms(audio_path, sr=sr, hop_length=hop_length)

    active = onsets_for_fit[(onsets_for_fit >= max(10_000.0, auto_offset_ms + 5_000.0))]
    if len(active) < 20:
        active = onsets_for_fit

    best_bpm = fold_bpm_into_range(raw_bpm, bpm_min, bpm_max)
    if len(active) >= 20:
        candidates: list[float] = []
        for mult in (0.5, 2.0 / 3.0, 0.75, 1.0, 4.0 / 3.0, 1.5, 2.0):
            cand = raw_bpm * mult
            if bpm_min <= cand <= bpm_max:
                candidates.append(cand)
        if not candidates:
            candidates = [best_bpm]

        best_score = float("inf")
        for cand in candidates:
            step16 = 15000.0 / cand
            phs = np.linspace(0.0, step16, 30, endpoint=False)
            med_err = min(
                float(np.median(np.abs((active - ph) / step16 - np.round((active - ph) / step16)) * step16))
                for ph in phs
            )
            # Small tie-breaker favoring integer/clean BPMs if errors are nearly identical
            if med_err < best_score - 0.5:
                best_score = med_err
                best_bpm = round(cand, 1)

    return round(raw_bpm, 2), best_bpm, auto_offset_ms


def estimate_auto_align_shift_ms(notes: list[OsuNote], ref_onsets_ms, search_radius_ms: int = 60) -> int:
    """Find constant global shift in [-radius, +radius] minimizing median distance to real audio onsets."""
    import numpy as np

    arr = ref_onsets_ms.strict_onsets_ms if isinstance(ref_onsets_ms, AudioReference) else ref_onsets_ms
    if not notes or arr is None or len(arr) == 0:
        return 0
    nt = np.array(sorted({n.start_ms for n in notes}), dtype=float)
    if nt.size == 0:
        return 0

    best_shift = 0
    best_med = float("inf")
    best_hit_rate = -1.0
    for shift in range(-search_radius_ms, search_radius_ms + 1, 2):
        d = np.min(np.abs((nt + shift)[:, None] - arr[None, :]), axis=1)
        med = float(np.median(d))
        hit_rate = float(np.mean(d <= 35.0))
        if (med < best_med - 0.3) or (abs(med - best_med) <= 0.3 and hit_rate > best_hit_rate):
            best_med = med
            best_hit_rate = hit_rate
            best_shift = shift
    return best_shift


def discover_beat_audio(osu_path: Path, out_dir: Path, input_path: Path) -> Path | None:
    """Prefer inst_raw.wav in nearby/separated directories, falling back to non-vocal audio."""
    candidates: list[Path] = []
    search_dirs = [
        osu_path.parent,
        out_dir,
        input_path.parent,
        input_path.parent / "separated",
        out_dir / "separated",
        Path(__file__).resolve().parent / "gui_output" / "separated",
    ]

    for d in search_dirs:
        if not d.exists():
            continue
        direct_inst = d / "inst_raw.wav"
        if direct_inst.is_file():
            return direct_inst
        for p in sorted(d.rglob("inst_raw.wav"), key=lambda x: x.stat().st_mtime, reverse=True):
            candidates.append(p)
    if candidates:
        return candidates[0]

    for d in (input_path.parent, osu_path.parent, out_dir):
        if not d.exists():
            continue
        for ext in ("*.wav", "*.mp3", "*.flac", "*.ogg", "*.m4a"):
            for p in sorted(d.glob(ext), key=lambda x: x.stat().st_mtime, reverse=True):
                low = p.name.lower()
                if "vocals_raw" in low or "vocals_clean" in low or low == "vocals.wav":
                    continue
                if p.name.lower() == "audio.mp3" and d.name == "_unpacked":
                    continue
                return p
    return None


def get_dominant_timing_point(beatmap: ParsedBeatmap) -> TimingPoint:
    """Return the uninherited timing point covering the most HitObjects (avoids 0-note intro TP drift)."""
    if len(beatmap.timing_points) <= 1 or not beatmap.notes:
        return beatmap.timing_points[0]
    tps = beatmap.timing_points
    counts = [0] * len(tps)
    tp_idx = 0
    for n in beatmap.notes:
        while tp_idx + 1 < len(tps) and n.start_ms >= tps[tp_idx + 1].offset_ms:
            tp_idx += 1
        counts[tp_idx] += 1
    best_i = max(range(len(tps)), key=lambda i: counts[i])
    return tps[best_i]


def resolve_tempo_and_offset(
    beatmap: ParsedBeatmap,
    *,
    audio_path: Path | None,
    manual_bpm: float | None,
    global_shift_ms: float,
    bpm_range: tuple[float, float],
    ref_onsets_ms=None,
    prefer_osu_bpm: bool = False,
) -> tuple[ParsedBeatmap, TempoAnalysis]:
    """Lock BPM strictly to --bpm if supplied, otherwise auto-detect from audio or use dominant .osu BPM."""
    base_tp = get_dominant_timing_point(beatmap)
    bpm_min, bpm_max = bpm_range

    raw_bpm: float | None = None
    auto_bpm: float | None = None
    auto_offset_ms: float | None = None

    if manual_bpm is None and not prefer_osu_bpm and audio_path is not None and audio_path.is_file():
        raw_bpm, auto_bpm, auto_offset_ms = analyze_audio_tempo_and_offset(
            audio_path,
            bpm_min=bpm_min,
            bpm_max=bpm_max,
            ref_onsets_ms=ref_onsets_ms,
        )

    if manual_bpm is not None:
        raw_bpm = round(base_tp.bpm, 2)
        final_bpm = float(manual_bpm)
        bpm_src = "手动锁定(--bpm)"
    elif prefer_osu_bpm:
        raw_bpm = round(base_tp.bpm, 2)
        final_bpm = fold_bpm_into_range(base_tp.bpm, bpm_min, bpm_max)
        bpm_src = "Mapperatorinator Super Timing"
    elif auto_bpm is not None:
        final_bpm = auto_bpm
        bpm_src = f"音频测算({audio_path.name})"
    else:
        raw_bpm = round(base_tp.bpm, 2)
        final_bpm = fold_bpm_into_range(base_tp.bpm, bpm_min, bpm_max)
        bpm_src = ".osu区间折算"

    # Grid anchor for Bar:Beat and 1/16 quantization: prefer audio first beat if detected, else .osu offset + global shift
    if auto_offset_ms is not None:
        grid_offset_ms = auto_offset_ms + global_shift_ms
    else:
        grid_offset_ms = base_tp.offset_ms + global_shift_ms

    beat_len_ms = 60000.0 / final_bpm if final_bpm > 0 else base_tp.beat_length_ms
    updated_tp = TimingPoint(offset_ms=grid_offset_ms, beat_length_ms=beat_len_ms, meter=base_tp.meter)
    updated_beatmap = ParsedBeatmap(
        title=beatmap.title,
        artist=beatmap.artist,
        creator=beatmap.creator,
        version=beatmap.version,
        circle_size=beatmap.circle_size,
        timing_points=[updated_tp],
        notes=beatmap.notes,
        mode=beatmap.mode,
        slider_multiplier=beatmap.slider_multiplier,
    )
    analysis = TempoAnalysis(
        raw_bpm=raw_bpm,
        final_bpm=final_bpm,
        grid_offset_ms=round(grid_offset_ms, 2),
        global_shift_ms=global_shift_ms,
        source_label=f"{bpm_src}, 全局偏移={global_shift_ms:+.1f}ms",
        audio_path=audio_path,
    )
    return updated_beatmap, analysis


def parse_osu_file(osu_path: Path) -> ParsedBeatmap:
    """Parse General, Metadata, Difficulty, TimingPoints, and HitObjects (std/taiko/mania) from an .osu file."""
    text = osu_path.read_text(encoding="utf-8-sig", errors="replace")
    section = None
    general: dict[str, str] = {}
    metadata: dict[str, str] = {}
    difficulty: dict[str, str] = {}
    timing_points: list[TimingPoint] = []
    sv_points: list[tuple[float, float]] = []  # (offset_ms, sv_multiplier)
    raw_hit_lines: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("//"):
            continue
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue

        if section in ("[General]", "[Metadata]", "[Difficulty]") and ":" in line:
            k, v = line.split(":", 1)
            target = general if section == "[General]" else (metadata if section == "[Metadata]" else difficulty)
            target[k.strip()] = v.strip()
        elif section == "[TimingPoints]":
            parts = line.split(",")
            if len(parts) < 2:
                continue
            offset_ms = float(parts[0])
            beat_length = float(parts[1])
            meter = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else 4
            uninherited = int(parts[6]) if len(parts) > 6 else (1 if beat_length > 0 else 0)
            if uninherited == 1 and beat_length > 0:
                timing_points.append(TimingPoint(offset_ms, beat_length, max(1, meter)))
                sv_points.append((offset_ms, 1.0))
            elif beat_length < 0:
                sv_mult = min(max(-100.0 / beat_length, 0.1), 10.0)
                sv_points.append((offset_ms, sv_mult))
        elif section == "[HitObjects]":
            raw_hit_lines.append(line)

    if not timing_points:
        timing_points.append(TimingPoint(offset_ms=0.0, beat_length_ms=500.0, meter=4))
    timing_points.sort(key=lambda tp: tp.offset_ms)
    sv_points.sort(key=lambda x: x[0])

    mode = int(general.get("Mode", "0")) if general.get("Mode", "").isdigit() else 0
    slider_multiplier = float(difficulty.get("SliderMultiplier", "1.4"))

    def _active_beat_len(ts_ms: float) -> float:
        bl = timing_points[0].beat_length_ms
        for tp in timing_points:
            if tp.offset_ms <= ts_ms:
                bl = tp.beat_length_ms
            else:
                break
        return bl

    def _active_sv(ts_ms: float) -> float:
        sv = 1.0
        for off, mult in sv_points:
            if off <= ts_ms:
                sv = mult
            else:
                break
        return sv

    notes: list[OsuNote] = []
    for line in raw_hit_lines:
        parts = line.split(",")
        if len(parts) < 5:
            continue
        raw_x = int(float(parts[0]))
        raw_y = int(float(parts[1]))
        start_ms = int(round(float(parts[2])))
        raw_type = int(parts[3])
        hitsound = int(parts[4]) if parts[4].lstrip("-").isdigit() else 0
        new_combo = bool(raw_type & 4)

        if mode == 1:
            # osu!taiko: keep circle notes (Don / Kat); skip drumrolls (bit 1) & spinners (bit 3)
            if not (raw_type & 1):
                continue
            is_kat = bool(hitsound & 2) or bool(hitsound & 8)
            lane = 0 if is_kat else 3  # Kat -> □, Don -> ○ (remapped idiomatically in convert_notes)
            notes.append(
                OsuNote(
                    lane=lane,
                    start_ms=start_ms,
                    end_ms=start_ms,
                    is_hold=False,
                    raw_x=raw_x,
                    raw_y=raw_y,
                    raw_type=raw_type,
                    hitsound=hitsound,
                    new_combo=new_combo,
                )
            )
        elif mode == 0:
            # osu!standard: circles & sliders (skip spinners bit 3)
            if raw_type & 8:
                continue
            is_slider = bool(raw_type & 2)
            end_ms = start_ms
            if is_slider and len(parts) >= 8:
                try:
                    slides = max(1, int(parts[6]))
                    px_len = float(parts[7])
                    bl = _active_beat_len(start_ms)
                    sv = _active_sv(start_ms)
                    dur_ms = (px_len / (slider_multiplier * 100.0 * sv)) * bl * slides
                    end_ms = start_ms + int(round(max(0.0, dur_ms)))
                except ValueError:
                    end_ms = start_ms
            lane = min(max(int(raw_x * 4 // 512), 0), 3)
            notes.append(
                OsuNote(
                    lane=lane,
                    start_ms=start_ms,
                    end_ms=max(start_ms, end_ms),
                    is_hold=is_slider and (end_ms > start_ms),
                    raw_x=raw_x,
                    raw_y=raw_y,
                    raw_type=raw_type,
                    hitsound=hitsound,
                    new_combo=new_combo,
                )
            )
        else:
            # osu!mania (mode=3) or catch
            lane = min(max(int(raw_x * 4 // 512), 0), 3)
            is_hold = bool(raw_type & 128)
            end_ms = start_ms
            if is_hold and len(parts) >= 6:
                end_part = parts[5].split(":", 1)[0]
                if end_part.lstrip("-").isdigit():
                    end_ms = int(end_part)
            notes.append(
                OsuNote(
                    lane=lane,
                    start_ms=start_ms,
                    end_ms=max(start_ms, end_ms),
                    is_hold=is_hold,
                    raw_x=raw_x,
                    raw_y=raw_y,
                    raw_type=raw_type,
                    hitsound=hitsound,
                    new_combo=new_combo,
                )
            )

    notes.sort(key=lambda n: (n.start_ms, n.lane))

    return ParsedBeatmap(
        title=metadata.get("TitleUnicode") or metadata.get("Title") or osu_path.stem,
        artist=metadata.get("ArtistUnicode") or metadata.get("Artist") or "",
        creator=metadata.get("Creator") or "",
        version=metadata.get("Version") or "",
        circle_size=float(difficulty.get("CircleSize", "4")),
        timing_points=timing_points,
        notes=notes,
        mode=mode,
        slider_multiplier=slider_multiplier,
    )


def format_bar_beat(time_ms: int, timing_points: list[TimingPoint]) -> str:
    """Convert millisecond timestamp into Bar:Beat (1-based) using active timing point."""
    active = timing_points[0]
    bar_offset = 0
    for idx, tp in enumerate(timing_points):
        if idx > 0:
            prev = timing_points[idx - 1]
            if time_ms < tp.offset_ms:
                break
            elapsed_beats = (tp.offset_ms - prev.offset_ms) / prev.beat_length_ms
            bar_offset += int(max(0.0, elapsed_beats) // prev.meter)
            active = tp

    rel_beats = round((time_ms - active.offset_ms) / active.beat_length_ms, 3)
    if rel_beats < 0:
        return f"000:{rel_beats:+.2f}"
    bar_delta, beat_rem = divmod(rel_beats, active.meter)
    bar_idx = bar_offset + int(bar_delta) + 1
    beat_in_bar = beat_rem + 1.0
    if beat_in_bar >= active.meter + 0.995:
        bar_idx += 1
        beat_in_bar = 1.0
    return f"{bar_idx:03d}:{beat_in_bar:05.2f}"


def shift_notes_globally(notes: list[OsuNote], global_shift_ms: float) -> tuple[list[OsuNote], int]:
    """Shift all note timestamps by global_shift_ms (+ delay, - advance), dropping < 0ms notes."""
    shift = int(round(global_shift_ms))
    if shift == 0:
        return notes, 0
    shifted: list[OsuNote] = []
    dropped_negative = 0
    for n in notes:
        new_start = n.start_ms + shift
        new_end = n.end_ms + shift
        if new_start < 0:
            dropped_negative += 1
            continue
        shifted.append(
            OsuNote(
                lane=n.lane,
                start_ms=new_start,
                end_ms=max(new_start, new_end),
                is_hold=n.is_hold,
                raw_x=n.raw_x,
                raw_type=n.raw_type,
                raw_y=n.raw_y,
                hitsound=n.hitsound,
                new_combo=n.new_combo,
            )
        )
    shifted.sort(key=lambda n: (n.start_ms, n.lane))
    return shifted, dropped_negative


def collapse_chords(
    notes: list[OsuNote],
    *,
    no_chords: bool,
    chord_window_ms: int,
    min_hold_ms: int,
) -> tuple[list[tuple[OsuNote, int]], int]:
    """Group simultaneous / near-simultaneous notes and keep 1 primary note when no_chords=True."""
    if not notes:
        return [], 0

    dropped_chords = 0
    if not no_chords:
        grouped: dict[int, list[OsuNote]] = {}
        for note in notes:
            grouped.setdefault(note.start_ms, []).append(note)
        result: list[tuple[OsuNote, int]] = []
        for ts in sorted(grouped):
            by_lane: dict[int, OsuNote] = {}
            for n in grouped[ts]:
                if n.lane not in by_lane or n.duration_ms > by_lane[n.lane].duration_ms:
                    by_lane[n.lane] = n
            deduped = sorted(by_lane.values(), key=lambda x: x.lane)
            for n in deduped:
                result.append((n, len(deduped)))
        return result, 0

    clusters: list[list[OsuNote]] = []
    anchor_ms = notes[0].start_ms
    current: list[OsuNote] = [notes[0]]
    for note in notes[1:]:
        if (note.start_ms - anchor_ms) < chord_window_ms:
            current.append(note)
        else:
            clusters.append(current)
            anchor_ms = note.start_ms
            current = [note]
    clusters.append(current)

    selected: list[tuple[OsuNote, int]] = []
    for cluster in clusters:
        if len(cluster) > 1:
            dropped_chords += len(cluster) - 1
            cluster_sorted = sorted(
                cluster,
                key=lambda n: (
                    0 if (n.is_hold and n.duration_ms >= min_hold_ms) else 1,
                    n.start_ms,
                    CHORD_PRIORITY[n.lane],
                ),
            )
            selected.append((cluster_sorted[0], 1))
        else:
            selected.append((cluster[0], 1))
    return selected, dropped_chords


def quantize_timestamp_to_16th(
    ts_ms: int,
    *,
    grid_origin_ms: float,
    grid_step_ms: float,
    tolerance_ms: float,
) -> tuple[int, int]:
    """Snap ts_ms to the nearest 1/16 grid line if within tolerance_ms. Returns (new_ms, delta_ms)."""
    if grid_step_ms <= 0:
        return ts_ms, 0
    step_idx = round((ts_ms - grid_origin_ms) / grid_step_ms)
    snapped = int(round(grid_origin_ms + step_idx * grid_step_ms))
    if snapped < 0:
        return ts_ms, 0
    delta = snapped - ts_ms
    if abs(delta) <= tolerance_ms:
        return snapped, delta
    return ts_ms, 0


def prune_ghost_notes_by_onsets(
    notes_with_chord: list[tuple[OsuNote, int]],
    ref_onsets_ms,
    max_dist_ms: float,
    energy_keep_thresh: float = 1.0,
) -> tuple[list[tuple[OsuNote, int]], int]:
    """Drop AI filler notes lacking both nearby sensitive/chroma onsets and local transient energy."""
    import numpy as np

    if ref_onsets_ms is None or max_dist_ms <= 0:
        return notes_with_chord, 0

    if isinstance(ref_onsets_ms, AudioReference):
        onset_arr = ref_onsets_ms.sensitive_onsets_ms
        max_env = ref_onsets_ms.max_norm_env
        sr = ref_onsets_ms.sr
        hop = ref_onsets_ms.hop_length
    else:
        onset_arr = ref_onsets_ms
        max_env = None
        sr, hop = 22050, 128

    if onset_arr is None or len(onset_arr) == 0:
        return notes_with_chord, 0

    win_frames = int(round(0.045 * sr / hop))
    kept: list[tuple[OsuNote, int]] = []
    dropped = 0
    for note, chord_size in notes_with_chord:
        idx = int(np.searchsorted(onset_arr, note.start_ms))
        dist = float("inf")
        if idx < len(onset_arr):
            dist = min(dist, abs(float(onset_arr[idx]) - note.start_ms))
        if idx > 0:
            dist = min(dist, abs(float(onset_arr[idx - 1]) - note.start_ms))

        strong_local = False
        if max_env is not None and len(max_env) > 0:
            f = int(round(note.start_ms / 1000.0 * sr / hop))
            lo = max(0, f - win_frames)
            hi = min(len(max_env), f + win_frames + 1)
            if hi > lo and float(np.max(max_env[lo:hi])) >= energy_keep_thresh:
                strong_local = True

        if dist <= max_dist_ms or strong_local:
            kept.append((note, chord_size))
        else:
            dropped += 1
    return kept, dropped


def convert_notes(
    beatmap: ParsedBeatmap,
    *,
    no_chords: bool,
    chord_window_ms: int,
    subdivision: int,
    min_gap_ms: float | None,
    stream_threshold_ms: float | None,
    alternate_streams: bool,
    quantize: bool,
    quantize_tol_ms: float,
    global_shift_ms: float,
    min_hold_ms: int,
    flying_time_ms: int,
    center_only: bool,
    pos_x: int,
    pos_y: int,
    angle: int,
    distance: int,
    amplitude: int,
    frequency: int,
    ref_onsets_ms=None,
    prune_ghosts: bool = True,
    ghost_max_dist_ms: float = 55.0,
) -> tuple[list[DivaNote], int, dict[str, float | int]]:
    """Apply global shift, chord stripping, ghost pruning, dynamic subdivision pruning, and stream ergonomics."""
    base_tp = get_dominant_timing_point(beatmap)
    bpm = base_tp.bpm
    effective_subdiv = max(1, int(subdivision))
    dynamic_min_interval = (60000.0 / bpm) / effective_subdiv * 0.85
    effective_min_gap = float(min_gap_ms) if min_gap_ms is not None else dynamic_min_interval
    effective_stream_threshold = (
        float(stream_threshold_ms) if stream_threshold_ms is not None else (30000.0 / bpm)
    )
    grid_step_16th = (60000.0 / bpm) / 4.0

    stats: dict[str, float | int] = {
        "raw_notes": len(beatmap.notes),
        "dropped_negative_shift": 0,
        "dropped_chord_notes": 0,
        "dropped_ghost_notes": 0,
        "dropped_dense_notes": 0,
        "quantized_notes": 0,
        "stream_merged_notes": 0,
        "alternated_notes": 0,
        "stream_groups": 0,
        "holds_kept": 0,
        "short_holds_degraded": 0,
        "chords_multi": 0,
        "effective_min_gap_ms": round(effective_min_gap, 2),
        "effective_stream_threshold_ms": round(effective_stream_threshold, 2),
        "grid_step_16th_ms": round(grid_step_16th, 2),
    }

    if not beatmap.notes:
        return [], flying_time_ms, stats

    # Step 0: Global time offset (--offset / auto-align)
    shifted_notes, dropped_neg = shift_notes_globally(beatmap.notes, global_shift_ms)
    stats["dropped_negative_shift"] = dropped_neg
    if not shifted_notes:
        return [], flying_time_ms, stats

    # Step 1: Chord filtering (< chord_window_ms when no_chords=True)
    chord_filtered, dropped_chords = collapse_chords(
        shifted_notes,
        no_chords=no_chords,
        chord_window_ms=chord_window_ms,
        min_hold_ms=min_hold_ms,
    )
    stats["dropped_chord_notes"] = dropped_chords

    # Step 1.5: Drop AI filler/ghost notes that have no nearby real audio/vocal onset
    if prune_ghosts and ref_onsets_ms is not None and len(ref_onsets_ms) > 0:
        chord_filtered, dropped_ghosts = prune_ghost_notes_by_onsets(
            chord_filtered,
            ref_onsets_ms,
            ghost_max_dist_ms,
        )
        stats["dropped_ghost_notes"] = dropped_ghosts

    # Step 2: Dynamic BPM-based minimum note spacing pruning (kills 1/32 glitch bursts)
    kept_notes: list[tuple[OsuNote, int]] = []
    last_kept_ms: int | None = None
    for note, chord_size in chord_filtered:
        if last_kept_ms is not None:
            if no_chords and (note.start_ms - last_kept_ms) < effective_min_gap:
                stats["dropped_dense_notes"] = int(stats["dropped_dense_notes"]) + 1
                continue
            if not no_chords and note.start_ms != last_kept_ms and (note.start_ms - last_kept_ms) < effective_min_gap:
                stats["dropped_dense_notes"] = int(stats["dropped_dense_notes"]) + 1
                continue
        kept_notes.append((note, chord_size))
        last_kept_ms = note.start_ms

    if not kept_notes:
        return [], flying_time_ms, stats

    # Step 3: 1/16 grid quantization (--quantize, tolerance <= 35ms)
    quantized_notes: list[tuple[OsuNote, int, int]] = []
    last_q_ms: int | None = None
    for note, chord_size in kept_notes:
        q_delta = 0
        q_start = note.start_ms
        q_end = note.end_ms
        if quantize:
            cand_start, cand_delta = quantize_timestamp_to_16th(
                note.start_ms,
                grid_origin_ms=base_tp.offset_ms,
                grid_step_ms=grid_step_16th,
                tolerance_ms=quantize_tol_ms,
            )
            # Prevent snapping two separate sequential notes onto the exact same grid slot
            collision = (
                last_q_ms is not None
                and ((no_chords or note.start_ms != last_q_ms) and (cand_start - last_q_ms) < effective_min_gap * 0.75)
            )
            if not collision and cand_delta != 0:
                q_start = cand_start
                q_delta = cand_delta
                if note.is_hold:
                    q_end = max(q_start, note.end_ms + cand_delta)
                stats["quantized_notes"] = int(stats["quantized_notes"]) + 1

        q_note = OsuNote(
            lane=note.lane,
            start_ms=q_start,
            end_ms=q_end,
            is_hold=note.is_hold,
            raw_x=note.raw_x,
            raw_type=note.raw_type,
            raw_y=note.raw_y,
            hitsound=note.hitsound,
            new_combo=note.new_combo,
        )
        quantized_notes.append((q_note, chord_size, q_delta))
        last_q_ms = q_start

    first_hit_ms = quantized_notes[0][0].start_ms
    effective_flying_ms = flying_time_ms
    if first_hit_ms < flying_time_ms:
        effective_flying_ms = max(100, first_hit_ms)
        print(
            f"[WARN] First note at {first_hit_ms} ms < flying_time {flying_time_ms} ms; "
            f"auto-adjusted TARGET_FLYING_TIME to {effective_flying_ms} ms."
        )
    flying_ticks = effective_flying_ms * DSC_TICKS_PER_MS

    # Step 4: Same-color stream merging + Taiko Don/Kat & Std combo-aware button phrasing + HOLD pruning
    diva_notes: list[DivaNote] = []
    cycle_idx = DIVA_COLOR_CYCLE.index(quantized_notes[0][0].lane)
    prev_hit_ms: int | None = None
    prev_assigned_lane: int = DIVA_COLOR_CYCLE[cycle_idx]
    prev_taiko_kat: bool | None = None
    in_stream = False
    streak_count = 1
    seen_multi_ts: set[int] = set()
    # Add +12ms rounding margin so 1/8 streams (e.g. 166 vs 167ms at 180 BPM) never jitter
    eff_stream_with_margin = effective_stream_threshold + 12.0
    # 1/16 rapid burst threshold (e.g. ~101ms at 180 BPM): force same-color in DIVA instead of rapid Don/Kat ping-pong
    fast_burst_ms = grid_step_16th + 18.0 if grid_step_16th > 0 else 105.0
    # Smooth DIVA horizontal stepping layout state (avoids jarring left-right teleporting on rapid streams)
    layout_x = 120_000
    layout_dir = 1
    layout_row_idx = 0
    layout_rows_y = (115_000, 145_000, 130_000)

    for note, chord_size, q_delta in quantized_notes:
        if chord_size > 1 and note.start_ms not in seen_multi_ts:
            seen_multi_ts.add(note.start_ms)
            stats["chords_multi"] = int(stats["chords_multi"]) + 1

        gap_prev_ms = None if prev_hit_ms is None else (note.start_ms - prev_hit_ms)
        stream_merged = False
        is_taiko_kat = bool(note.hitsound & 2) or bool(note.hitsound & 8)

        if gap_prev_ms is None:
            streak_count = 1
            assigned_lane = DIVA_COLOR_CYCLE[cycle_idx]
            spec = LANE_TO_DIVA[assigned_lane]
            phrase_tag = "起始音符" + ("[Taiko-Kat]" if (beatmap.mode == 1 and is_taiko_kat) else ("[Taiko-Don]" if beatmap.mode == 1 else ""))
        elif gap_prev_ms == 0 and not no_chords:
            assigned_lane = note.lane
            spec = LANE_TO_DIVA[assigned_lane]
            phrase_tag = "同步多押"
        elif gap_prev_ms < eff_stream_with_margin:
            stream_merged = True
            streak_count += 1
            stats["stream_merged_notes"] = int(stats["stream_merged_notes"]) + 1
            if not in_stream:
                stats["stream_groups"] = int(stats["stream_groups"]) + 1
                in_stream = True

            base_lane = DIVA_COLOR_CYCLE[cycle_idx]
            if beatmap.mode == 1:
                if gap_prev_ms <= fast_burst_ms:
                    # 1/16 rapid burst: lock to previous button for ergonomic DIVA same-color stream
                    assigned_lane = prev_assigned_lane
                    spec = LANE_TO_DIVA[assigned_lane]
                    phrase_tag = f"同色极速连打(锁{spec['symbol']}, 第{streak_count}连, Δt={gap_prev_ms}ms)"
                else:
                    # 1/8 stream: allow Don/Kat phrasing only if not rapid ping-pong
                    alt_lane = ALTERNATE_PAIR[base_lane]
                    assigned_lane = alt_lane if is_taiko_kat else base_lane
                    spec = LANE_TO_DIVA[assigned_lane]
                    dk_label = "Kat" if is_taiko_kat else "Don"
                    phrase_tag = f"太鼓1/8连打({dk_label}->{spec['symbol']}, 第{streak_count}连, Δt={gap_prev_ms}ms)"
            elif alternate_streams and streak_count > ALTERNATE_STREAK_TRIGGER:
                alt_lane = ALTERNATE_PAIR[base_lane]
                assigned_lane = alt_lane if (streak_count % 2 == 1) else base_lane
                spec = LANE_TO_DIVA[assigned_lane]
                base_sym = LANE_TO_DIVA[base_lane]["symbol"]
                alt_sym = LANE_TO_DIVA[alt_lane]["symbol"]
                stats["alternated_notes"] = int(stats["alternated_notes"]) + 1
                phrase_tag = f"双键交替({base_sym}<->{alt_sym}, 第{streak_count}连, Δt={gap_prev_ms}ms)"
            else:
                assigned_lane = base_lane
                spec = LANE_TO_DIVA[assigned_lane]
                phrase_tag = f"同色连打(继承{spec['symbol']}, 第{streak_count}连, Δt={gap_prev_ms}ms)"
        else:
            in_stream = False
            streak_count = 1
            cycle_idx = (cycle_idx + 1) % len(DIVA_COLOR_CYCLE)
            base_lane = DIVA_COLOR_CYCLE[cycle_idx]
            if beatmap.mode == 1 and is_taiko_kat:
                assigned_lane = ALTERNATE_PAIR[base_lane]
                spec = LANE_TO_DIVA[assigned_lane]
                phrase_tag = f"太鼓换气(Kat->{spec['symbol']}, Δt={gap_prev_ms}ms)"
            else:
                assigned_lane = base_lane
                spec = LANE_TO_DIVA[assigned_lane]
                phrase_tag = f"换气轮换(->{spec['symbol']}, Δt={gap_prev_ms}ms)"

        prev_assigned_lane = assigned_lane
        prev_taiko_kat = is_taiko_kat
        is_valid_hold = note.is_hold and note.duration_ms >= min_hold_ms
        short_degraded = note.is_hold and not is_valid_hold

        if is_valid_hold:
            stats["holds_kept"] = int(stats["holds_kept"]) + 1
            button_type = spec["hold_type"]
            hold_end_ms = note.end_ms
            hold_duration_ms = note.duration_ms
        else:
            if short_degraded:
                stats["short_holds_degraded"] = int(stats["short_holds_degraded"]) + 1
            button_type = spec["tap_type"]
            hold_end_ms = None
            hold_duration_ms = 0

        if center_only:
            note_x = pos_x
            note_y = min(max(pos_y, 30_000), DIVA_SCREEN_HEIGHT - 30_000)
        elif beatmap.mode == 0:
            # Map osu!standard 512x384 2D coordinates directly into safe DIVA canvas
            note_x = int(round(75_000 + min(max(note.raw_x, 0), 512) / 512.0 * 330_000))
            note_y = int(round(65_000 + min(max(note.raw_y, 0), 384) / 384.0 * 140_000))
        elif beatmap.mode == 1:
            # Smooth DIVA-style stepping flow across canvas instead of 4-lane teleporting
            if gap_prev_ms is None:
                layout_x = 120_000
                layout_dir = 1
                layout_row_idx = 0
            elif gap_prev_ms >= 600:
                # New phrase: switch row smoothly and flip direction if near edge
                layout_row_idx = (layout_row_idx + 1) % len(layout_rows_y)
                if layout_x >= 320_000:
                    layout_dir = -1
                elif layout_x <= 160_000:
                    layout_dir = 1
            else:
                step_x = 24_000 if gap_prev_ms <= fast_burst_ms else 32_000
                next_x = layout_x + layout_dir * step_x
                if next_x > 390_000 or next_x < 90_000:
                    layout_dir *= -1
                    layout_row_idx = (layout_row_idx + 1) % len(layout_rows_y)
                    next_x = layout_x + layout_dir * step_x
                layout_x = next_x
            note_x = min(max(layout_x, 60_000), DIVA_SCREEN_WIDTH - 60_000)
            note_y = layout_rows_y[layout_row_idx]
        else:
            offset_from_center = DEFAULT_LANE_X[assigned_lane] - DEFAULT_CENTER_X
            note_x = min(max(pos_x + offset_from_center, 40_000), DIVA_SCREEN_WIDTH - 40_000)
            note_y = min(max(pos_y, 30_000), DIVA_SCREEN_HEIGHT - 30_000)

        hit_ticks = note.start_ms * DSC_TICKS_PER_MS
        spawn_ticks = max(0, hit_ticks - flying_ticks)
        bar_beat = format_bar_beat(note.start_ms, beatmap.timing_points)

        diva_notes.append(
            DivaNote(
                hit_ms=note.start_ms,
                hit_ticks=hit_ticks,
                spawn_ticks=spawn_ticks,
                lane=assigned_lane,
                orig_lane=note.lane,
                button_type=button_type,
                button_symbol=spec["symbol"],
                button_name=spec["name"],
                is_hold=is_valid_hold,
                hold_end_ms=hold_end_ms,
                hold_duration_ms=hold_duration_ms,
                short_hold_degraded=short_degraded,
                chord_size=chord_size,
                gap_prev_ms=gap_prev_ms,
                stream_merged=stream_merged,
                quantize_delta_ms=q_delta,
                phrase_tag=phrase_tag,
                bar_beat=bar_beat,
                pos_x=note_x,
                pos_y=note_y,
                angle=angle,
                distance=distance,
                amplitude=amplitude,
                frequency=frequency,
            )
        )
        prev_hit_ms = note.start_ms

    return diva_notes, effective_flying_ms, stats


def write_dsc(
    diva_notes: list[DivaNote],
    beatmap: ParsedBeatmap,
    flying_time_ms: int,
    output_dsc: Path,
) -> None:
    """Write Project DIVA Future Tone / Mega Mix+ binary .dsc script with locked BAR_TIME_SET BPM."""
    base_tp = get_dominant_timing_point(beatmap)
    words: list[int] = [
        OP_TIME,
        0,
        OP_MUSIC_PLAY,
        OP_BAR_TIME_SET,
        int(round(base_tp.bpm)),
        max(0, base_tp.meter - 1),
        OP_TARGET_FLYING_TIME,
        flying_time_ms,
    ]

    last_spawn_ticks: int | None = None
    for note in diva_notes:
        if note.spawn_ticks != last_spawn_ticks:
            words.extend((OP_TIME, note.spawn_ticks))
            last_spawn_ticks = note.spawn_ticks
        words.extend((
            OP_TARGET,
            note.button_type,
            note.pos_x,
            note.pos_y,
            note.angle,
            note.distance,
            note.amplitude,
            note.frequency,
        ))

    words.append(OP_END)
    payload = struct.pack("<I", DSC_HEADER_FT) + struct.pack(f"<{len(words)}i", *words)
    output_dsc.parent.mkdir(parents=True, exist_ok=True)
    output_dsc.write_bytes(payload)


def write_timeline_preview(
    diva_notes: list[DivaNote],
    beatmap: ParsedBeatmap,
    flying_time_ms: int,
    stats: dict[str, float | int],
    params: dict[str, object],
    output_txt: Path,
    tempo_analysis: TempoAnalysis | None = None,
) -> None:
    """Write human-readable timeline_preview.txt marking tempo lock, pruning, quantization, and streams."""
    base_tp = get_dominant_timing_point(beatmap)
    tempo_line = (
        f"# 测速校准: 原始 BPM={tempo_analysis.raw_bpm} -> 锁定/修正 BPM={tempo_analysis.final_bpm} "
        f"| 网格基准={tempo_analysis.grid_offset_ms:.2f} ms | 全局偏移={tempo_analysis.global_shift_ms:+.1f} ms ({tempo_analysis.source_label})"
        if tempo_analysis is not None
        else f"# 测速校准: BPM={base_tp.bpm:.3f} | 网格基准={base_tp.offset_ms:.2f} ms"
    )
    mode_names = {0: "osu!standard", 1: "osu!taiko", 2: "osu!catch", 3: "osu!mania"}
    mode_label = mode_names.get(beatmap.mode, f"mode={beatmap.mode}")
    lines = [
        f"# {mode_label} -> Project DIVA Mega Mix+ 手感优化转换时间轴预览",
        f"# 曲名: {beatmap.artist} - {beatmap.title} [{beatmap.version}]",
        tempo_line,
        f"# 基础 BPM: {base_tp.bpm:.3f} | 拍号: {base_tp.meter}/4 | FlyingTime: {flying_time_ms} ms | DSC头: BAR_TIME_SET({int(round(base_tp.bpm))}, {max(0, base_tp.meter - 1)})",
        (
            f"# 优化参数: no_chords={params['no_chords']} (window<{params['chord_window']}ms), "
            f"subdivision=1/{int(params['subdivision']) * 4} (min_interval={stats['effective_min_gap_ms']}ms), "
            f"stream_threshold={stats['effective_stream_threshold_ms']}ms, alternate_streams={params['alternate_streams']}, "
            f"quantize={params['quantize']} (1/16={stats['grid_step_16th_ms']}ms), min_hold={params['min_hold']}ms"
        ),
        (
            f"# 统计: 原始={stats['raw_notes']} | 过滤多押={stats['dropped_chord_notes']} | "
            f"过滤空拍垫键={stats.get('dropped_ghost_notes', 0)} | 抽稀碎音={stats['dropped_dense_notes']} | 网格吸附={stats['quantized_notes']} | "
            f"连打合并={stats['stream_merged_notes']} ({stats['stream_groups']}段, 交替={stats['alternated_notes']}) | "
            f"保留长条={stats['holds_kept']} | 短长条退化={stats['short_holds_degraded']} | 最终输出={len(diva_notes)}"
        ),
        "毫秒时间戳 | 拍号 | 按键 | 类型 | 手感标注与备注",
    ]

    for note in diva_notes:
        if note.is_hold:
            kind = f"HOLD (type={note.button_type}, hold_end={note.hold_end_ms}ms, dur={note.hold_duration_ms}ms)"
        elif note.short_hold_degraded:
            kind = f"TAP (type={note.button_type}, 短长条退化<{params['min_hold']}ms)"
        else:
            kind = f"TAP (type={note.button_type})"

        btn = f"{note.button_symbol} ({note.button_name})"
        q_str = f"Q{note.quantize_delta_ms:+d}ms | " if note.quantize_delta_ms != 0 else ""
        extra = f"{note.phrase_tag} | {q_str}spawn={note.spawn_ticks} | pos=({note.pos_x},{note.pos_y})"
        lines.append(f"{note.hit_ms:>8d} ms | {note.bar_beat} | {btn:<13} | {kind:<42} | {extra}")

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_json_summary(
    diva_notes: list[DivaNote],
    beatmap: ParsedBeatmap,
    flying_time_ms: int,
    output_json: Path,
) -> None:
    """Optionally export structured JSON with quantization, stream-merge metadata, and hold_end."""
    base_tp = get_dominant_timing_point(beatmap)
    payload = {
        "title": beatmap.title,
        "artist": beatmap.artist,
        "version": beatmap.version,
        "bpm": round(base_tp.bpm, 4),
        "grid_offset_ms": base_tp.offset_ms,
        "meter": base_tp.meter,
        "flying_time_ms": flying_time_ms,
        "ticks_per_second": 100_000,
        "notes": [
            {
                "hit_ms": n.hit_ms,
                "hit_ticks": n.hit_ticks,
                "spawn_ticks": n.spawn_ticks,
                "bar_beat": n.bar_beat,
                "lane": n.lane,
                "orig_lane": n.orig_lane,
                "button": n.button_name,
                "symbol": n.button_symbol,
                "dsc_type": n.button_type,
                "is_hold": n.is_hold,
                "hold_end_ms": n.hold_end_ms,
                "hold_end_ticks": n.hold_end_ms * DSC_TICKS_PER_MS if n.hold_end_ms is not None else None,
                "gap_prev_ms": n.gap_prev_ms,
                "quantize_delta_ms": n.quantize_delta_ms,
                "stream_merged": n.stream_merged,
                "phrase_tag": n.phrase_tag,
                "pos_x": n.pos_x,
                "pos_y": n.pos_y,
                "angle": n.angle,
                "distance": n.distance,
                "amplitude": n.amplitude,
                "frequency": n.frequency,
            }
            for n in diva_notes
        ],
    }
    output_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def discover_latest_chart() -> Path | None:
    """Scan common workspace, Mug-Diffusion, and temp dirs for the latest .osu or .osz."""
    search_roots = [
        Path.cwd(),
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent / "Mug-Diffusion",
        Path(tempfile.gettempdir()) / "gradio",
        Path.home() / "Desktop" / "xz",
    ]
    candidates: list[Path] = []
    for root in search_roots:
        if not root.exists():
            continue
        for ext in ("*.osu", "*.osz"):
            candidates.extend(root.rglob(ext))
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def resolve_osu_inputs(input_path: Path, extract_dir: Path, diff_filter: str | None, convert_all: bool) -> list[Path]:
    """Return .osu paths from either a direct .osu file or an unpacked .osz archive."""
    if input_path.suffix.lower() == ".osu":
        return [input_path]
    if input_path.suffix.lower() != ".osz":
        raise ValueError(f"Unsupported input format: {input_path} (expected .osu or .osz)")

    unpack_dir = extract_dir / "_unpacked"
    unpack_dir.mkdir(parents=True, exist_ok=True)
    osu_files: list[Path] = []
    with zipfile.ZipFile(input_path, "r") as zf:
        for member in sorted(zf.namelist()):
            if member.lower().endswith(".osu"):
                target = unpack_dir / Path(member).name
                target.write_bytes(zf.read(member))
                osu_files.append(target)

    if not osu_files:
        raise FileNotFoundError(f"No .osu chart found inside {input_path}")

    print(f"Found {len(osu_files)} .osu chart(s) in {input_path.name}:")
    for idx, p in enumerate(osu_files, 1):
        print(f"  [{idx}] {p.name}")

    if diff_filter:
        matched = [p for p in osu_files if diff_filter.lower() in p.name.lower()]
        if not matched:
            raise FileNotFoundError(f"No .osu matching '--diff {diff_filter}'")
        return matched

    return osu_files if convert_all else [osu_files[0]]


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert 4K osu!mania (.osu/.osz) charts into DIVA Mega Mix+ .dsc with strict BPM locking & ergonomic filtering."
    )
    parser.add_argument("input", nargs="?", type=Path, help="Path to .osu or .osz file (auto-discovers latest if omitted)")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory (defaults to input file's folder)")
    parser.add_argument("--diff", type=str, default=None, help="Filter .osu difficulty name inside .osz (e.g. 'AI v1')")
    parser.add_argument("--all", action="store_true", help="Convert all .osu difficulties inside an .osz archive")
    parser.add_argument("--audio", type=Path, default=None, help="Optional audio path (prefers inst_raw.wav) for auto BPM detection")
    parser.add_argument("--bpm", type=float, default=None, help="Lock true BPM (e.g. --bpm 120) written directly to .dsc BAR_TIME_SET")
    parser.add_argument(
        "--offset",
        type=float,
        default=None,
        help="Manual global time shift in ms (+ delays, - advances; default: auto-align to audio if available, else 0)",
    )
    align_group = parser.add_mutually_exclusive_group()
    align_group.add_argument("--auto-align", dest="auto_align", action="store_true", help="Auto-align note timing against audio onsets (default: enabled)")
    align_group.add_argument("--no-auto-align", dest="auto_align", action="store_false", help="Disable audio cross-correlation timing shift")
    parser.set_defaults(auto_align=True)

    ghost_group = parser.add_mutually_exclusive_group()
    ghost_group.add_argument("--prune-ghosts", dest="prune_ghosts", action="store_true", help="Drop AI filler notes without nearby audio/vocal onsets (default: enabled when audio exists)")
    ghost_group.add_argument("--no-prune-ghosts", dest="prune_ghosts", action="store_false", help="Keep all AI filler notes without onset verification")
    parser.set_defaults(prune_ghosts=True)
    parser.add_argument("--ghost-max-dist", type=float, default=55.0, help="Max ms from real sensitive/chroma onset to keep note (default: 55)")
    parser.add_argument(
        "--bpm-range",
        nargs=2,
        type=float,
        default=list(DEFAULT_BPM_RANGE),
        metavar=("MIN", "MAX"),
        help=f"Allowed BPM fold range when --bpm is omitted (default: {DEFAULT_BPM_RANGE[0]:g} {DEFAULT_BPM_RANGE[1]:g})",
    )

    chord_group = parser.add_mutually_exclusive_group()
    chord_group.add_argument(
        "--no-chords",
        dest="no_chords",
        action="store_true",
        help="Strip simultaneous/near-simultaneous chords (default: enabled)",
    )
    chord_group.add_argument(
        "--allow-chords",
        dest="no_chords",
        action="store_false",
        help="Keep simultaneous chords instead of stripping them",
    )
    parser.set_defaults(no_chords=True)

    parser.add_argument(
        "--chord-window",
        type=int,
        default=DEFAULT_CHORD_WINDOW_MS,
        help=f"Time window in ms for treating notes as chords when --no-chords is enabled (default: {DEFAULT_CHORD_WINDOW_MS})",
    )
    parser.add_argument(
        "--subdivision",
        type=int,
        default=DEFAULT_SUBDIVISION,
        help=f"Beat subdivision for dynamic min spacing: 4=1/16, 2=1/8 (default: {DEFAULT_SUBDIVISION})",
    )
    parser.add_argument(
        "--min-gap",
        type=float,
        default=None,
        help="Optional explicit min interval override in ms (default: dynamic (60000/bpm)/subdivision*0.85)",
    )
    parser.add_argument(
        "--stream-threshold",
        type=float,
        default=None,
        help="Fast stream interval threshold in ms (default: half beat = 30000/bpm)",
    )
    parser.add_argument(
        "--alternate-streams",
        action="store_true",
        help="Switch >4 consecutive stream hits to ergonomic two-button alternation (e.g. ○ <-> □)",
    )

    quant_group = parser.add_mutually_exclusive_group()
    quant_group.add_argument(
        "--quantize",
        dest="quantize",
        action="store_true",
        help="Snap filtered notes to 1/16 beat grid within tolerance (default: disabled)",
    )
    quant_group.add_argument(
        "--no-quantize",
        dest="quantize",
        action="store_false",
        help="Disable 1/16 beat grid quantization (default)",
    )
    parser.set_defaults(quantize=False)

    parser.add_argument(
        "--quantize-tol",
        type=float,
        default=DEFAULT_QUANTIZE_TOL_MS,
        help=f"Max snap tolerance in ms for --quantize (default: {DEFAULT_QUANTIZE_TOL_MS:g})",
    )
    parser.add_argument(
        "--min-hold",
        "--min-hold-ms",
        dest="min_hold",
        type=int,
        default=DEFAULT_MIN_HOLD_MS,
        help=f"Minimum hold duration in ms to keep as HOLD; shorter holds become TAP (default: {DEFAULT_MIN_HOLD_MS})",
    )
    parser.add_argument("--flying-time-ms", type=int, default=DEFAULT_FLYING_TIME_MS, help="TARGET_FLYING_TIME in ms (default: 500)")
    parser.add_argument("--center-only", action="store_true", help="Place all buttons at exact screen center instead of horizontal lane spread")
    parser.add_argument("--pos-x", type=int, default=DEFAULT_CENTER_X, help="Base target X in DIVA 480000x270000 space (default: 240000)")
    parser.add_argument("--pos-y", type=int, default=DEFAULT_CENTER_Y, help="Base target Y in DIVA 480000x270000 space (default: 135000)")
    parser.add_argument("--angle", type=int, default=DEFAULT_ANGLE, help="Default flying angle in 1/1000 deg (default: 0)")
    parser.add_argument("--distance", type=int, default=DEFAULT_DISTANCE, help="Default flying distance (default: 120000)")
    parser.add_argument("--amplitude", type=int, default=DEFAULT_AMPLITUDE, help="Default flying wave amplitude (default: 500)")
    parser.add_argument("--frequency", type=int, default=DEFAULT_FREQUENCY, help="Default flying wave frequency (default: 2)")
    parser.add_argument("--json", action="store_true", help="Also emit structured .json summary")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    input_path = args.input or discover_latest_chart()
    if input_path is None or not input_path.exists():
        print("Error: No .osu or .osz input file found. Please pass a file path.")
        return 1

    out_dir = args.out_dir or input_path.resolve().parent
    osu_paths = resolve_osu_inputs(input_path.resolve(), out_dir, args.diff, args.all)
    bpm_range = (float(args.bpm_range[0]), float(args.bpm_range[1]))

    opt_params = {
        "no_chords": args.no_chords,
        "chord_window": args.chord_window,
        "subdivision": args.subdivision,
        "alternate_streams": args.alternate_streams,
        "quantize": args.quantize,
        "min_hold": args.min_hold,
    }

    for idx, osu_path in enumerate(osu_paths):
        beatmap = parse_osu_file(osu_path)
        if abs(beatmap.circle_size - 4.0) > 0.01:
            print(f"[WARN] {osu_path.name}: CircleSize={beatmap.circle_size}, expected 4K mania.")

        beat_audio = (
            args.audio.resolve()
            if args.audio is not None
            else discover_beat_audio(osu_path, out_dir, input_path.resolve())
        )
        ref_onsets_ms = None
        if beat_audio is not None and beat_audio.is_file():
            ref_onsets_ms = collect_reference_onsets_ms(beat_audio)

        if args.offset is not None:
            effective_global_shift = float(args.offset)
        elif args.auto_align and ref_onsets_ms is not None and len(ref_onsets_ms) > 0:
            effective_global_shift = float(estimate_auto_align_shift_ms(beatmap.notes, ref_onsets_ms))
        else:
            effective_global_shift = 0.0

        beatmap, tempo_analysis = resolve_tempo_and_offset(
            beatmap,
            audio_path=beat_audio,
            manual_bpm=args.bpm,
            global_shift_ms=effective_global_shift,
            bpm_range=bpm_range,
            ref_onsets_ms=ref_onsets_ms,
        )

        diva_notes, effective_flying_ms, stats = convert_notes(
            beatmap,
            no_chords=args.no_chords,
            chord_window_ms=args.chord_window,
            subdivision=args.subdivision,
            min_gap_ms=args.min_gap,
            stream_threshold_ms=args.stream_threshold,
            alternate_streams=args.alternate_streams,
            quantize=args.quantize,
            quantize_tol_ms=args.quantize_tol,
            global_shift_ms=effective_global_shift,
            min_hold_ms=args.min_hold,
            flying_time_ms=args.flying_time_ms,
            center_only=args.center_only,
            pos_x=args.pos_x,
            pos_y=args.pos_y,
            angle=args.angle,
            distance=args.distance,
            amplitude=args.amplitude,
            frequency=args.frequency,
            ref_onsets_ms=ref_onsets_ms,
            prune_ghosts=args.prune_ghosts,
            ghost_max_dist_ms=args.ghost_max_dist,
        )

        dsc_name = f"{osu_path.stem}.dsc"
        preview_name = "timeline_preview.txt" if len(osu_paths) == 1 else f"{osu_path.stem}_timeline_preview.txt"
        dsc_path = out_dir / dsc_name
        preview_path = out_dir / preview_name

        write_dsc(diva_notes, beatmap, effective_flying_ms, dsc_path)
        write_timeline_preview(
            diva_notes,
            beatmap,
            effective_flying_ms,
            stats,
            opt_params,
            preview_path,
            tempo_analysis=tempo_analysis,
        )

        base_tp = beatmap.timing_points[0]
        print(f"\n=== Converted [{idx + 1}/{len(osu_paths)}]: {osu_path.name} ===")
        print(
            f"节拍锁定: 原始BPM={tempo_analysis.raw_bpm} -> 最终BPM={tempo_analysis.final_bpm} "
            f"| 全局偏移={tempo_analysis.global_shift_ms:+.1f} ms | 网格基准={tempo_analysis.grid_offset_ms:.2f} ms "
            f"[{tempo_analysis.source_label}]"
        )
        print(
            f"动态参数: 1/{args.subdivision * 4}分音 min_interval={stats['effective_min_gap_ms']} ms | "
            f"半拍连打阈值={stats['effective_stream_threshold_ms']} ms | "
            f"交替连打={args.alternate_streams} | 1/16网格吸附={args.quantize}"
        )
        print(
            f"DSC 节拍头: BAR_TIME_SET(bpm={int(round(base_tp.bpm))}, sig={max(0, base_tp.meter - 1)} [4/4]), "
            f"TARGET_FLYING_TIME({effective_flying_ms} ms)"
        )
        print(
            f"Notes: raw={stats['raw_notes']} -> exported={len(diva_notes)} | "
            f"dropped_chords={stats['dropped_chord_notes']}, dropped_ghosts={stats.get('dropped_ghost_notes', 0)}, "
            f"dropped_dense={stats['dropped_dense_notes']}, quantized={stats['quantized_notes']}, "
            f"stream_merged={stats['stream_merged_notes']} ({stats['stream_groups']} groups, alternated={stats['alternated_notes']}), "
            f"holds={stats['holds_kept']}, degraded_holds={stats['short_holds_degraded']}"
        )
        print(f"DSC output     : {dsc_path} ({dsc_path.stat().st_size} bytes)")
        print(f"Preview output : {preview_path}")

        if args.json:
            json_path = out_dir / f"{osu_path.stem}.json"
            write_json_summary(diva_notes, beatmap, effective_flying_ms, json_path)
            print(f"JSON output    : {json_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
