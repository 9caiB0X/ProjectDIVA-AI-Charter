"""Generate Project DIVA Mega Mix+ / Comfy Studio .dsc charts directly from audio
using BS-Roformer separated stems (vocals_raw.wav + inst_raw.wav) and
OpenVPI SOME (Singing-Oriented MIDI Extractor, PyTorch GPU) — with strict 1/16 beat grid locking.

Completely bypasses osu!mania / MuG Diffusion:
  - Vocal sections -> SOME singing-oriented note boundaries & pitch (no piano vibrato splitting)
  - Instrumental interludes -> backtrack=True rhythmic & lead-synth attack onsets from inst_raw.wav
  - Grid phase -> anchored on backtrack=True drum/kick attack transients + vocal attack consensus
"""

from __future__ import annotations

import argparse
import importlib
import json
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import yaml

import extract_vocals
import osu_to_diva

# DIVA .dsc constants reused from osu_to_diva
DSC_HEADER_FT = osu_to_diva.DSC_HEADER_FT
DSC_TICKS_PER_MS = osu_to_diva.DSC_TICKS_PER_MS
OP_END = osu_to_diva.OP_END
OP_TIME = osu_to_diva.OP_TIME
OP_TARGET = osu_to_diva.OP_TARGET
OP_MUSIC_PLAY = osu_to_diva.OP_MUSIC_PLAY
OP_BAR_TIME_SET = osu_to_diva.OP_BAR_TIME_SET
OP_TARGET_FLYING_TIME = osu_to_diva.OP_TARGET_FLYING_TIME

LANE_TO_DIVA = osu_to_diva.LANE_TO_DIVA
DIVA_COLOR_CYCLE = osu_to_diva.DIVA_COLOR_CYCLE
ALTERNATE_PAIR = osu_to_diva.ALTERNATE_PAIR

# Default SOME paths
WORKSPACE_DIR = Path(__file__).resolve().parent
DEFAULT_SOME_DIR = WORKSPACE_DIR / "SOME"
DEFAULT_SOME_CKPT = (
    DEFAULT_SOME_DIR
    / "pretrained"
    / "0119_continuous256_5spk"
    / "model_ckpt_steps_100000_simplified.ckpt"
)

# Safe screen bounds inside DIVA FT 480000 x 270000 logical canvas
PLAY_X_MIN = 80_000
PLAY_X_MAX = 400_000
PLAY_Y_MIN = 75_000
PLAY_Y_MAX = 195_000

_SOME_CACHE: dict[str, tuple[object, dict]] = {}


@dataclass(frozen=True)
class RawMidiNote:
    start_ms: int
    end_ms: int
    pitch_midi: int
    amplitude: float
    source: str  # "vocal" or "inst"

    @property
    def duration_ms(self) -> int:
        return max(0, self.end_ms - self.start_ms)


@dataclass(frozen=True)
class DivaChartNote:
    hit_ms: int
    hit_ticks: int
    spawn_ticks: int
    end_ms: int
    duration_ms: int
    pitch_midi: int
    pitch_name: str
    source: str
    lane: int
    button_type: int
    button_symbol: str
    button_name: str
    is_hold: bool
    gap_prev_ms: int | None
    phrase_tag: str
    bar_beat: str
    pos_x: int
    pos_y: int
    angle: int
    distance: int
    amplitude: int
    frequency: int


def _load_some_model(ckpt_path: Path) -> tuple[object, dict]:
    key = str(ckpt_path.resolve())
    if key in _SOME_CACHE:
        return _SOME_CACHE[key]

    some_root = str(DEFAULT_SOME_DIR.resolve())
    if some_root not in sys.path:
        sys.path.insert(0, some_root)

    import inference  # type: ignore

    cfg_path = ckpt_path.with_name("config.yaml")
    if not cfg_path.is_file():
        raise FileNotFoundError(f"SOME config.yaml not found next to checkpoint: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    infer_cls_str = inference.task_inference_mapping[config["task_cls"]]
    pkg, cls_name = infer_cls_str.rsplit(".", 1)
    infer_cls = getattr(importlib.import_module(pkg), cls_name)
    infer_ins = infer_cls(config=config, model_path=ckpt_path)
    _SOME_CACHE[key] = (infer_ins, config)
    return infer_ins, config


def transcribe_some_vocals(
    vocals_wav: Path,
    *,
    ckpt_path: Path = DEFAULT_SOME_CKPT,
    min_note_ms: int = 55,
    slicer_threshold_db: float = -40.0,
) -> list[RawMidiNote]:
    """Run OpenVPI SOME singing-oriented MIDI extractor on vocals_raw.wav."""
    import librosa

    if not ckpt_path.is_file():
        raise FileNotFoundError(f"SOME checkpoint not found: {ckpt_path}")

    t0 = time.perf_counter()
    infer_ins, config = _load_some_model(ckpt_path)

    some_root = str(DEFAULT_SOME_DIR.resolve())
    if some_root not in sys.path:
        sys.path.insert(0, some_root)
    from utils.slicer2 import Slicer  # type: ignore

    sr = int(config["audio_sample_rate"])
    waveform, _ = librosa.load(str(vocals_wav), sr=sr, mono=True)
    slicer = Slicer(sr=sr, threshold=slicer_threshold_db, max_sil_kept=1000)
    chunks = slicer.slice(waveform)
    midis = infer_ins.infer([c["waveform"] for c in chunks])
    elapsed = time.perf_counter() - t0

    notes: list[RawMidiNote] = []
    for c, seg in zip(chunks, midis):
        t_s = float(c["offset"])
        for pitch, dur, is_rest in zip(seg["note_midi"], seg["note_dur"], seg["note_rest"]):
            dur_s = float(dur)
            st_ms = int(round(t_s * 1000.0))
            en_ms = int(round((t_s + dur_s) * 1000.0))
            if not bool(is_rest) and (en_ms - st_ms) >= min_note_ms:
                p_int = int(np.clip(round(float(pitch)), 36, 96))
                notes.append(
                    RawMidiNote(
                        start_ms=st_ms,
                        end_ms=en_ms,
                        pitch_midi=p_int,
                        amplitude=1.0,
                        source="vocal",
                    )
                )
            t_s += dur_s

    notes.sort(key=lambda n: n.start_ms)
    print(f"[SOME/vocal] {vocals_wav.name}: {len(notes)} vocal notes ({len(chunks)} chunks) in {elapsed:.2f}s")
    return notes


def transcribe_basic_pitch(
    audio_path: Path,
    *,
    source: str,
    onset_threshold: float,
    frame_threshold: float,
    min_note_len_ms: float,
    min_freq: float,
    max_freq: float,
    amp_threshold: float,
) -> list[RawMidiNote]:
    """Optional fallback: Basic Pitch ONNX transcription."""
    from basic_pitch import ICASSP_2022_MODEL_PATH
    from basic_pitch.inference import predict

    t0 = time.perf_counter()
    _, _, note_events = predict(
        str(audio_path),
        model_or_model_path=ICASSP_2022_MODEL_PATH,
        onset_threshold=onset_threshold,
        frame_threshold=frame_threshold,
        minimum_note_length=min_note_len_ms,
        minimum_frequency=min_freq,
        maximum_frequency=max_freq,
    )
    elapsed = time.perf_counter() - t0
    print(f"[BasicPitch/{source}] {audio_path.name}: {len(note_events)} raw events in {elapsed:.2f}s")

    notes: list[RawMidiNote] = []
    for st_s, en_s, pitch, amp, _ in note_events:
        if float(amp) < amp_threshold:
            continue
        st_ms = int(round(float(st_s) * 1000.0))
        en_ms = max(st_ms, int(round(float(en_s) * 1000.0)))
        notes.append(
            RawMidiNote(
                start_ms=st_ms,
                end_ms=en_ms,
                pitch_midi=int(pitch),
                amplitude=float(amp),
                source=source,
            )
        )
    notes.sort(key=lambda n: (n.start_ms, -n.amplitude, -n.pitch_midi))
    return notes


def collapse_polyphonic_to_lead(
    notes: list[RawMidiNote],
    *,
    cluster_window_ms: int = 55,
) -> list[RawMidiNote]:
    """Collapse simultaneous MIDI events into 1 clean lead melody note."""
    if not notes:
        return []

    clusters: list[list[RawMidiNote]] = []
    anchor = notes[0].start_ms
    cur = [notes[0]]
    for n in notes[1:]:
        if (n.start_ms - anchor) <= cluster_window_ms:
            cur.append(n)
        else:
            clusters.append(cur)
            anchor = n.start_ms
            cur = [n]
    clusters.append(cur)

    lead_notes: list[RawMidiNote] = []
    for cluster in clusters:
        best = max(cluster, key=lambda n: (n.amplitude + 0.004 * n.pitch_midi, n.duration_ms))
        max_end = max(n.end_ms for n in cluster if n.amplitude >= best.amplitude * 0.8)
        lead_notes.append(
            RawMidiNote(
                start_ms=best.start_ms,
                end_ms=max(best.end_ms, max_end),
                pitch_midi=best.pitch_midi,
                amplitude=best.amplitude,
                source=best.source,
            )
        )
    return lead_notes


def find_silent_vocal_windows(
    vocal_notes: list[RawMidiNote],
    total_duration_ms: int,
    *,
    min_gap_ms: int = 1200,
    margin_ms: int = 250,
    include_intro_before_vocals: bool = False,
) -> list[tuple[int, int]]:
    """Find interlude/drop intervals where lead vocals are silent for >= min_gap_ms."""
    if not vocal_notes:
        return [(margin_ms, max(margin_ms, total_duration_ms - margin_ms))]

    windows: list[tuple[int, int]] = []
    if include_intro_before_vocals and vocal_notes[0].start_ms >= min_gap_ms + 3000:
        windows.append((1500, vocal_notes[0].start_ms - margin_ms))

    last_end = vocal_notes[0].end_ms
    for n in vocal_notes[1:]:
        if n.start_ms - last_end >= min_gap_ms:
            windows.append((last_end + margin_ms, n.start_ms - margin_ms))
        last_end = max(last_end, n.end_ms)

    if total_duration_ms - last_end >= min_gap_ms + 1000:
        windows.append((last_end + margin_ms, total_duration_ms - 500))

    return [(a, b) for a, b in windows if b > a + 300]


def extract_interlude_attack_notes(
    inst_wav: Path,
    windows: list[tuple[int, int]],
    *,
    bpm: float,
    delta: float = 0.08,
) -> list[RawMidiNote]:
    """Detect crisp backtrack=True attack onsets inside silent-vocal interludes from inst_raw.wav."""
    import librosa

    if not windows or not inst_wav.is_file():
        return []

    sr, hop = 22050, 128
    y, sr = librosa.load(str(inst_wav), sr=sr, mono=True)
    # Melodic lead + snare/kick punch band; backtrack=True aligns to true transient attack (not peak)
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmin=80.0, fmax=4500.0)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=hop)[0]
    rms_thresh = float(np.percentile(rms, 35))
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, hop_length=hop)[0]
    c_lo = float(np.percentile(centroid, 15))
    c_hi = max(c_lo + 200.0, float(np.percentile(centroid, 85)))

    # Space interlude hits at least ~1/8th note apart so drops feel rhythmic and clean
    min_wait_frames = max(1, int(round((30.0 / bpm) * 0.85 * sr / hop)))
    peak_frames = librosa.onset.onset_detect(
        onset_envelope=oenv,
        sr=sr,
        hop_length=hop,
        delta=delta,
        pre_max=3,
        post_max=3,
        pre_avg=8,
        post_avg=8,
        wait=min_wait_frames,
        backtrack=True,
        units="frames",
    )

    result: list[RawMidiNote] = []
    for fr in peak_frames:
        fr_i = int(fr)
        t_ms = int(round((fr_i * hop / sr) * 1000.0))
        if not any(a <= t_ms <= b for a, b in windows):
            continue
        if fr_i < len(rms) and rms[fr_i] < rms_thresh:
            continue
        # Map spectral brightness to a musical pseudo-MIDI pitch (C4..C5) for pleasant Y sweep
        c_val = float(centroid[min(fr_i, len(centroid) - 1)])
        norm_c = min(1.0, max(0.0, (c_val - c_lo) / (c_hi - c_lo)))
        pseudo_midi = int(round(60 + norm_c * 14))
        result.append(RawMidiNote(start_ms=t_ms, end_ms=t_ms + 80, pitch_midi=pseudo_midi, amplitude=0.8, source="inst"))

    result.sort(key=lambda n: n.start_ms)
    return result


def detect_bpm_and_grid_phase(
    inst_path: Path,
    vocals_path: Path,
    *,
    vocal_notes: list[RawMidiNote],
    manual_bpm: float | None,
    bpm_range: tuple[float, float],
) -> tuple[float, float, float, int]:
    """Detect exact BPM and true attack-aligned 1/16 beat grid origin (ms)."""
    import librosa

    ref = osu_to_diva.collect_reference_onsets_ms(inst_path)
    raw_bpm, auto_bpm, auto_offset = osu_to_diva.analyze_audio_tempo_and_offset(
        inst_path,
        bpm_min=bpm_range[0],
        bpm_max=bpm_range[1],
        ref_onsets_ms=ref,
    )
    final_bpm = float(manual_bpm) if manual_bpm is not None else auto_bpm

    # Snap near-integer BPMs (within 0.45 BPM) so Comfy Studio's integer BAR_TIME_SET stays rock-solid
    if manual_bpm is None:
        nearest_int = round(final_bpm)
        if abs(final_bpm - nearest_int) <= 0.45:
            final_bpm = float(nearest_int)

    step16 = 15000.0 / final_bpm

    # Compute true transient ATTACK phase using backtrack=True low-band kicks + SOME vocal attacks
    y, sr = librosa.load(str(inst_path), sr=22050, mono=True)
    hop = 128
    oenv_kick = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop, fmin=30.0, fmax=500.0, n_mels=24)
    kick_attacks = librosa.onset.onset_detect(
        onset_envelope=oenv_kick,
        sr=sr,
        hop_length=hop,
        delta=0.12,
        backtrack=True,
        units="time",
    ) * 1000.0
    kick_active = kick_attacks[kick_attacks >= 10_000.0] if len(kick_attacks[kick_attacks >= 10_000.0]) >= 20 else kick_attacks

    phase_points: list[np.ndarray] = []
    if len(kick_active) >= 10:
        phase_points.append(kick_active)
    if len(vocal_notes) >= 20:
        phase_points.append(np.array([float(n.start_ms) for n in vocal_notes], dtype=float))

    if phase_points:
        all_pts = np.concatenate(phase_points)
        phs = np.linspace(0.0, step16, 160, endpoint=False)
        best_phase = float(
            min(
                phs,
                key=lambda ph: float(
                    np.median(np.abs((all_pts - ph) / step16 - np.round((all_pts - ph) / step16)) * step16)
                ),
            )
        )
        grid_origin = best_phase + round((auto_offset - best_phase) / step16) * step16
    else:
        grid_origin = auto_offset

    dur_s = float(librosa.get_duration(path=str(vocals_path)))
    return raw_bpm, final_bpm, round(grid_origin, 2), int(round(dur_s * 1000.0))


def build_diva_chart(
    raw_notes: list[RawMidiNote],
    *,
    bpm: float,
    grid_origin_ms: float,
    global_shift_ms: float,
    subdivision: int,
    quantize: bool,
    alternate_streams: bool,
    min_hold_ms: int,
    flying_time_ms: int,
    melodic_layout: bool,
) -> tuple[list[DivaChartNote], int, dict[str, float | int]]:
    """Snap notes strictly to 1/16 grid, prune dense collisions, assign DIVA buttons/HOLDs & layout."""
    import librosa

    min_interval_ms = (60000.0 / bpm) / max(1, subdivision) * 0.85
    # +12ms margin prevents integer rounding flip-flops on 1/8 streams (e.g. 166 vs 167ms at 180 BPM)
    stream_threshold_ms = (30000.0 / bpm) + 12.0
    step_ms = (60000.0 / bpm) / max(1, subdivision)
    # Strict full-cell tolerance (half grid step + 2ms) so ZERO notes float off-beat when quantize=True
    strict_tol_ms = step_ms * 0.52 + 2.0

    stats: dict[str, float | int] = {
        "raw_notes": len(raw_notes),
        "vocal_notes": 0,
        "inst_notes": 0,
        "dropped_dense": 0,
        "quantized_notes": 0,
        "holds_kept": 0,
        "stream_merged": 0,
        "alternated": 0,
        "min_interval_ms": round(min_interval_ms, 2),
        "stream_threshold_ms": round(stream_threshold_ms, 2),
    }

    if not raw_notes:
        return [], flying_time_ms, stats

    # Step 1: Shift + optional strict grid snap FIRST, then deduplicate collisions cleanly
    shift_int = int(round(global_shift_ms))
    snapped_candidates: list[RawMidiNote] = []
    for n in sorted(raw_notes, key=lambda x: (x.start_ms, -x.amplitude)):
        st = n.start_ms + shift_int
        en = max(st, n.end_ms + shift_int)
        if st < 0:
            continue
        if quantize:
            cand, delta = osu_to_diva.quantize_timestamp_to_16th(
                st,
                grid_origin_ms=grid_origin_ms,
                grid_step_ms=step_ms,
                tolerance_ms=strict_tol_ms,
            )
            if delta != 0:
                st = cand
                en = max(st, en + delta)
                stats["quantized_notes"] = int(stats["quantized_notes"]) + 1
        snapped_candidates.append(RawMidiNote(st, en, n.pitch_midi, n.amplitude, n.source))

    # Step 2: Deduplicate notes closer than min_interval_ms (prefer vocal over inst, longer over tiny blip)
    snapped_candidates.sort(key=lambda x: (x.start_ms, 0 if x.source == "vocal" else 1, -x.duration_ms))
    snapped_notes: list[RawMidiNote] = []
    for n in snapped_candidates:
        if snapped_notes and (n.start_ms - snapped_notes[-1].start_ms) < min_interval_ms:
            stats["dropped_dense"] = int(stats["dropped_dense"]) + 1
            continue
        snapped_notes.append(n)

    if not snapped_notes:
        return [], flying_time_ms, stats

    pitches = [n.pitch_midi for n in snapped_notes]
    p_lo = float(np.percentile(pitches, 10))
    p_hi = float(np.percentile(pitches, 90))
    p_span = max(6.0, p_hi - p_lo)

    first_hit_ms = snapped_notes[0].start_ms
    eff_flying_ms = flying_time_ms if first_hit_ms >= flying_time_ms else max(100, first_hit_ms)
    flying_ticks = eff_flying_ms * DSC_TICKS_PER_MS
    tp_list = [osu_to_diva.TimingPoint(offset_ms=grid_origin_ms, beat_length_ms=60000.0 / bpm, meter=4)]

    diva_notes: list[DivaChartNote] = []
    cycle_idx = 0
    streak = 1
    phrase_step = 0
    sweep_dir = 1
    prev_ms: int | None = None

    for idx, n in enumerate(snapped_notes):
        if n.source == "vocal":
            stats["vocal_notes"] = int(stats["vocal_notes"]) + 1
        else:
            stats["inst_notes"] = int(stats["inst_notes"]) + 1

        next_start = snapped_notes[idx + 1].start_ms if idx + 1 < len(snapped_notes) else n.end_ms
        eff_dur = min(n.duration_ms, max(0, next_start - n.start_ms - 40)) if idx + 1 < len(snapped_notes) else n.duration_ms
        is_hold = (n.source == "vocal") and (eff_dur >= min_hold_ms)

        gap_ms = None if prev_ms is None else (n.start_ms - prev_ms)
        if gap_ms is None:
            streak = 1
            assigned_lane = DIVA_COLOR_CYCLE[cycle_idx]
            spec = LANE_TO_DIVA[assigned_lane]
            tag = f"起始音符[{n.source}]"
        elif gap_ms < stream_threshold_ms:
            streak += 1
            stats["stream_merged"] = int(stats["stream_merged"]) + 1
            base_lane = DIVA_COLOR_CYCLE[cycle_idx]
            if alternate_streams and streak > 4:
                alt_lane = ALTERNATE_PAIR[base_lane]
                assigned_lane = alt_lane if (streak % 2 == 1) else base_lane
                spec = LANE_TO_DIVA[assigned_lane]
                stats["alternated"] = int(stats["alternated"]) + 1
                tag = f"双键交替({LANE_TO_DIVA[base_lane]['symbol']}<->{LANE_TO_DIVA[alt_lane]['symbol']}, 第{streak}连, Δt={gap_ms}ms)[{n.source}]"
            else:
                assigned_lane = base_lane
                spec = LANE_TO_DIVA[assigned_lane]
                tag = f"同色连打(继承{spec['symbol']}, 第{streak}连, Δt={gap_ms}ms)[{n.source}]"
        else:
            streak = 1
            cycle_idx = (cycle_idx + 1) % len(DIVA_COLOR_CYCLE)
            assigned_lane = DIVA_COLOR_CYCLE[cycle_idx]
            spec = LANE_TO_DIVA[assigned_lane]
            tag = f"换气轮换(->{spec['symbol']}, Δt={gap_ms}ms)[{n.source}]"
            if gap_ms >= 750:
                phrase_step = 0
                sweep_dir = -sweep_dir

        if is_hold:
            stats["holds_kept"] = int(stats["holds_kept"]) + 1
            btn_type = spec["hold_type"]
        else:
            btn_type = spec["tap_type"]

        if melodic_layout:
            norm_p = min(1.0, max(0.0, (n.pitch_midi - p_lo) / p_span))
            pos_y = int(round(PLAY_Y_MAX - norm_p * (PLAY_Y_MAX - PLAY_Y_MIN)))
            col_slot = phrase_step % 8
            frac_x = col_slot / 7.0 if sweep_dir > 0 else (7 - col_slot) / 7.0
            pos_x = int(round(PLAY_X_MIN + frac_x * (PLAY_X_MAX - PLAY_X_MIN)))
            phrase_step += 1
        else:
            pos_x = osu_to_diva.DEFAULT_LANE_X[assigned_lane]
            pos_y = osu_to_diva.DEFAULT_CENTER_Y

        hit_ticks = n.start_ms * DSC_TICKS_PER_MS
        spawn_ticks = max(0, hit_ticks - flying_ticks)
        bar_beat = osu_to_diva.format_bar_beat(n.start_ms, tp_list)

        diva_notes.append(
            DivaChartNote(
                hit_ms=n.start_ms,
                hit_ticks=hit_ticks,
                spawn_ticks=spawn_ticks,
                end_ms=n.start_ms + eff_dur if is_hold else n.start_ms,
                duration_ms=eff_dur if is_hold else 0,
                pitch_midi=n.pitch_midi,
                pitch_name=librosa.midi_to_note(n.pitch_midi),
                source=n.source,
                lane=assigned_lane,
                button_type=btn_type,
                button_symbol=spec["symbol"],
                button_name=spec["name"],
                is_hold=is_hold,
                gap_prev_ms=gap_ms,
                phrase_tag=tag,
                bar_beat=bar_beat,
                pos_x=pos_x,
                pos_y=pos_y,
                angle=osu_to_diva.DEFAULT_ANGLE,
                distance=osu_to_diva.DEFAULT_DISTANCE,
                amplitude=osu_to_diva.DEFAULT_AMPLITUDE,
                frequency=osu_to_diva.DEFAULT_FREQUENCY,
            )
        )
        prev_ms = n.start_ms

    return diva_notes, eff_flying_ms, stats


def write_dsc_from_midi(notes: list[DivaChartNote], bpm: float, flying_time_ms: int, output_dsc: Path) -> None:
    """Write binary Project DIVA Future Tone / Mega Mix+ .dsc script."""
    words: list[int] = [
        OP_TIME,
        0,
        OP_MUSIC_PLAY,
        OP_BAR_TIME_SET,
        int(round(bpm)),
        3,
        OP_TARGET_FLYING_TIME,
        flying_time_ms,
    ]
    last_spawn: int | None = None
    for n in notes:
        if n.spawn_ticks != last_spawn:
            words.extend((OP_TIME, n.spawn_ticks))
            last_spawn = n.spawn_ticks
        words.extend((
            OP_TARGET,
            n.button_type,
            n.pos_x,
            n.pos_y,
            n.angle,
            n.distance,
            n.amplitude,
            n.frequency,
        ))
    words.append(OP_END)
    payload = struct.pack("<I", DSC_HEADER_FT) + struct.pack(f"<{len(words)}i", *words)
    output_dsc.parent.mkdir(parents=True, exist_ok=True)
    output_dsc.write_bytes(payload)


def write_preview_from_midi(
    notes: list[DivaChartNote],
    *,
    title: str,
    engine: str,
    raw_bpm: float,
    final_bpm: float,
    grid_origin_ms: float,
    global_shift_ms: float,
    stats: dict[str, float | int],
    output_txt: Path,
) -> None:
    lines = [
        f"# BS-Roformer + {engine.upper()} (歌声转MIDI直出) -> Project DIVA Mega Mix+ 时间轴预览",
        f"# 曲名: {title}",
        f"# 节拍校准: 原始BPM={raw_bpm:.2f} -> 最终BPM={final_bpm:.1f} | 网格基准={grid_origin_ms:.2f} ms | 全局偏移={global_shift_ms:+.1f} ms | DSC头: BAR_TIME_SET({int(round(final_bpm))}, 3)",
        (
            f"# 统计: 原始音符={stats['raw_notes']} -> 输出={len(notes)} "
            f"(人声={stats['vocal_notes']}, 间奏伴奏={stats['inst_notes']}, 抽稀={stats['dropped_dense']}, "
            f"拍线锁定={stats['quantized_notes']}, 连打={stats['stream_merged']}/交替={stats['alternated']}, 长条={stats['holds_kept']})"
        ),
        "毫秒时间戳 | 拍号 | 音高 | 按键 | 类型 | 手感标注与备注",
    ]
    for n in notes:
        kind = f"HOLD (type={n.button_type}, dur={n.duration_ms}ms)" if n.is_hold else f"TAP (type={n.button_type})"
        btn = f"{n.button_symbol} ({n.button_name})"
        extra = f"{n.phrase_tag} | spawn={n.spawn_ticks} | pos=({n.pos_x},{n.pos_y})"
        lines.append(f"{n.hit_ms:>8d} ms | {n.bar_beat} | {n.pitch_name:<4} | {btn:<13} | {kind:<26} | {extra}")

    output_txt.parent.mkdir(parents=True, exist_ok=True)
    output_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")


def generate_diva_from_stems(
    vocals_wav: Path,
    inst_wav: Path,
    *,
    out_dir: Path,
    stem_name: str,
    engine: str = "some",
    some_ckpt: Path = DEFAULT_SOME_CKPT,
    manual_bpm: float | None = None,
    global_shift_ms: float = 0.0,
    bpm_range: tuple[float, float] = (85.0, 195.0),
    subdivision: int = 4,
    quantize: bool = True,
    alternate_streams: bool = True,
    min_hold_ms: int = 450,
    flying_time_ms: int = 500,
    min_vocal_note_ms: int = 55,
    interlude_delta: float = 0.08,
    vocal_onset_thresh: float = 0.50,
    vocal_amp_thresh: float = 0.42,
    include_interludes: bool = True,
    melodic_layout: bool = True,
    export_json: bool = True,
) -> tuple[Path, Path, Path | None, dict[str, object]]:
    """End-to-end stem-to-DIVA generation returning (dsc_path, preview_path, json_path, summary)."""
    if engine == "some":
        vocal_lead = transcribe_some_vocals(
            vocals_wav,
            ckpt_path=some_ckpt,
            min_note_ms=min_vocal_note_ms,
        )
    else:
        vocal_raw = transcribe_basic_pitch(
            vocals_wav,
            source="vocal",
            onset_threshold=vocal_onset_thresh,
            frame_threshold=0.32,
            min_note_len_ms=65.0,
            min_freq=130.0,
            max_freq=1200.0,
            amp_threshold=vocal_amp_thresh,
        )
        vocal_lead = collapse_polyphonic_to_lead(vocal_raw, cluster_window_ms=55)

    raw_bpm, final_bpm, grid_origin_ms, total_dur_ms = detect_bpm_and_grid_phase(
        inst_wav,
        vocals_wav,
        vocal_notes=vocal_lead,
        manual_bpm=manual_bpm,
        bpm_range=bpm_range,
    )

    combined = list(vocal_lead)
    interlude_windows: list[tuple[int, int]] = []
    if include_interludes and inst_wav.is_file():
        interlude_windows = find_silent_vocal_windows(vocal_lead, total_dur_ms, min_gap_ms=1200, margin_ms=250)
        if interlude_windows:
            interlude_notes = extract_interlude_attack_notes(
                inst_wav,
                interlude_windows,
                bpm=final_bpm,
                delta=interlude_delta,
            )
            combined.extend(interlude_notes)

    diva_notes, eff_flying, stats = build_diva_chart(
        combined,
        bpm=final_bpm,
        grid_origin_ms=grid_origin_ms,
        global_shift_ms=global_shift_ms,
        subdivision=subdivision,
        quantize=quantize,
        alternate_streams=alternate_streams,
        min_hold_ms=min_hold_ms,
        flying_time_ms=flying_time_ms,
        melodic_layout=melodic_layout,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "some" if engine == "some" else "basic_pitch"
    dsc_path = out_dir / f"{stem_name}_{suffix}.dsc"
    preview_path = out_dir / "timeline_preview.txt"
    write_dsc_from_midi(diva_notes, final_bpm, eff_flying, dsc_path)
    write_preview_from_midi(
        diva_notes,
        title=stem_name,
        engine=engine,
        raw_bpm=raw_bpm,
        final_bpm=final_bpm,
        grid_origin_ms=grid_origin_ms,
        global_shift_ms=global_shift_ms,
        stats=stats,
        output_txt=preview_path,
    )

    json_path: Path | None = None
    if export_json:
        json_path = out_dir / f"{stem_name}_{suffix}.json"
        json_path.write_text(
            json.dumps(
                {
                    "title": stem_name,
                    "engine": engine,
                    "raw_bpm": raw_bpm,
                    "bpm": final_bpm,
                    "grid_offset_ms": grid_origin_ms,
                    "global_shift_ms": global_shift_ms,
                    "interlude_windows_ms": interlude_windows,
                    "stats": stats,
                    "notes": [n.__dict__ for n in diva_notes],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    summary = {
        "engine": engine,
        "raw_bpm": raw_bpm,
        "bpm": final_bpm,
        "grid_origin_ms": grid_origin_ms,
        "interlude_count": len(interlude_windows),
        "exported_notes": len(diva_notes),
        "stats": stats,
    }
    return dsc_path, preview_path, json_path, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct Audio -> BS-Roformer -> SOME Singing MIDI -> Project DIVA Mega Mix+ .dsc generator."
    )
    parser.add_argument("input", type=Path, help="Path to song audio (.mp3/.wav/etc.) OR vocals_raw.wav")
    parser.add_argument("--inst", type=Path, default=None, help="Optional inst_raw.wav path when passing vocals_raw.wav")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--engine", choices=["some", "basic-pitch"], default="some", help="Vocal MIDI engine (default: some)")
    parser.add_argument("--some-ckpt", type=Path, default=DEFAULT_SOME_CKPT, help="Path to SOME .ckpt file")
    parser.add_argument("--bpm", type=float, default=None, help="Manual BPM override (default: auto-detect)")
    parser.add_argument("--offset", type=float, default=0.0, help="Global time shift in ms (+ delay / - advance)")
    parser.add_argument("--bpm-range", nargs=2, type=float, default=[85.0, 195.0], metavar=("MIN", "MAX"))
    parser.add_argument("--subdivision", type=int, default=4, help="Grid subdivision per beat: 4=1/16, 2=1/8 (default: 4)")
    parser.add_argument("--min-hold", type=int, default=450, help="Min sustained vocal ms for HOLD (default: 450)")
    parser.add_argument("--flying-time-ms", type=int, default=500, help="TARGET_FLYING_TIME in ms (default: 500)")
    parser.add_argument("--min-vocal-note-ms", type=int, default=55, help="Min SOME vocal note duration ms (default: 55)")
    parser.add_argument("--interlude-delta", type=float, default=0.08, help="Interlude onset peak sensitivity (default: 0.08)")
    parser.add_argument("--no-interludes", action="store_true", help="Chart vocals only")
    parser.add_argument("--no-quantize", dest="quantize", action="store_false", help="Disable strict 1/16 grid lock")
    parser.set_defaults(quantize=True)
    parser.add_argument("--no-alternate", dest="alternate_streams", action="store_false", help="Disable >4 streak alternation")
    parser.set_defaults(alternate_streams=True)
    parser.add_argument("--static-layout", action="store_true", help="Use fixed 4-column center layout")
    parser.add_argument("--json", action="store_true", help="Also emit JSON summary")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    inp = args.input.resolve()
    if not inp.is_file():
        print(f"Error: input file not found: {inp}")
        return 1

    if "vocal" in inp.name.lower() and inp.suffix.lower() == ".wav":
        vocals_wav = inp
        inst_wav = args.inst.resolve() if args.inst else (inp.parent / "inst_raw.wav")
        stem_name = inp.parent.name
        out_dir = (args.out_dir or (inp.parent / "diva_some")).resolve()
    else:
        sep_dir = (args.out_dir / "separated") if args.out_dir else (inp.parent / "separated")
        vocals_wav, _, inst_wav = extract_vocals.extract_vocals(inp, out_dir=sep_dir, skip_clean=True)
        stem_name = inp.stem[:48].strip() or "track"
        out_dir = (args.out_dir or (inp.parent / "diva_some" / stem_name)).resolve()

    dsc_path, preview_path, json_path, summary = generate_diva_from_stems(
        vocals_wav,
        inst_wav,
        out_dir=out_dir,
        stem_name=stem_name,
        engine=args.engine,
        some_ckpt=args.some_ckpt,
        manual_bpm=args.bpm,
        global_shift_ms=args.offset,
        bpm_range=(float(args.bpm_range[0]), float(args.bpm_range[1])),
        subdivision=args.subdivision,
        quantize=args.quantize,
        alternate_streams=args.alternate_streams,
        min_hold_ms=args.min_hold,
        flying_time_ms=args.flying_time_ms,
        min_vocal_note_ms=args.min_vocal_note_ms,
        interlude_delta=args.interlude_delta,
        include_interludes=not args.no_interludes,
        melodic_layout=not args.static_layout,
        export_json=args.json,
    )

    stats = summary["stats"]
    print(f"\n=== Direct {args.engine.upper()} Vocal-MIDI -> DIVA Completed: {stem_name} ===")
    print(
        f"BPM: raw={summary['raw_bpm']} -> final={summary['bpm']} | grid_origin={summary['grid_origin_ms']}ms | "
        f"BAR_TIME_SET({int(round(summary['bpm']))}, 3)"
    )
    print(
        f"Notes: raw={stats['raw_notes']} -> exported={summary['exported_notes']} "
        f"(vocal={stats['vocal_notes']}, interlude_inst={stats['inst_notes']}, "
        f"interludes={summary['interlude_count']}, holds={stats['holds_kept']}, grid_locked={stats['quantized_notes']})"
    )
    print(f"DSC output     : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    print(f"Preview output : {preview_path}")
    if json_path:
        print(f"JSON output    : {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
