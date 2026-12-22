"""Local RTX 3060 Ti autoregressive inference for DIVA-V32 -> Project DIVA Mega Mix+ .dsc.

Generates full Project DIVA charts directly from audio:
- Exact 10ms timing + 12 DIVA button types (Tri/Cir/Cro/Squ Tap & Hold, Slide L/R) + 2D screen (X, Y)
- 20% lookback sliding window across the full song for seamless phrase & rhythm continuity
- Grammar-constrained decoding guarantees monotonic timestamps and valid (TIME, BUTTON, POS) triplets
- Optional gentle 1/16 beat-grid snapping (when --bpm is supplied)

Usage:
    python diva_v32/infer_diva_v32.py "001 - 1.001(Av116786301241138,P1).mp3" \
        --ckpt diva_v32/checkpoints/best_diva_v32 --diff extreme --bpm 180 --offset 4240
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessor, LogitsProcessorList

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for cand in (SCRIPT_DIR, ROOT_DIR, ROOT_DIR / "Mapperatorinator" / "osuT5"):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import osu_to_diva
from osuT5.model import Mapperatorinator
from osuT5.tokenizer import Tokenizer
from diva_tokenizer import (
    BTN_INFO,
    BTN_TO_DSC_TYPE,
    DivaEvent,
    DivaV32Codec,
    V32_SR,
    V32_WIN_MS,
    V32_WIN_SAMPLES,
)


class DivaGrammarLogitsProcessor(LogitsProcessor):
    """Enforce monotonic [TIME_SHIFT, COLUMN, POS]* + map_eos + eos grammar."""

    def __init__(self, codec: DivaV32Codec, prompt_len: int, min_t_step: int = 0) -> None:
        self.c = codec
        self.prompt_len = prompt_len
        self.min_t_step = min_t_step

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        # Works for batch size 1 (fast local inference)
        seq = input_ids[0].tolist()
        gen = seq[self.prompt_len :]
        neg_inf = torch.finfo(scores.dtype).min

        # Check if map_eos was just emitted
        if gen and gen[-1] == self.c.map_eos:
            mask = torch.full_like(scores, neg_inf)
            mask[:, self.c.eos_id] = scores[:, self.c.eos_id]
            return mask

        phase = len(gen) % 3
        mask = torch.full_like(scores, neg_inf)
        if phase == 0:
            # Expect TIME_SHIFT >= last_t_step (or map_eos)
            last_t = self.min_t_step
            for tok_id in reversed(seq):
                if self.c.t_start <= tok_id <= self.c.t_end:
                    last_t = max(last_t, tok_id - self.c.t_start)
                    break
            lo = self.c.t_start + min(last_t, self.c.t_end - self.c.t_start)
            mask[:, lo : self.c.t_end + 1] = scores[:, lo : self.c.t_end + 1]
            mask[:, self.c.map_eos] = scores[:, self.c.map_eos]
        elif phase == 1:
            mask[:, self.c.col_start : self.c.col_end + 1] = scores[:, self.c.col_start : self.c.col_end + 1]
        else:
            mask[:, self.c.pos_start : self.c.pos_end + 1] = scores[:, self.c.pos_start : self.c.pos_end + 1]
        return mask


def format_bar_beat(hit_ms: int, bpm: float, offset_ms: float, meter: int = 4) -> str:
    beat_len = 60000.0 / bpm
    rel_beats = (hit_ms - offset_ms) / beat_len
    if rel_beats < 0:
        return f"Pre{rel_beats:+.2f}"
    rel_beats = round(rel_beats, 2)
    bar = int(rel_beats // meter) + 1
    beat = round(rel_beats - (bar - 1) * meter, 2) + 1.0
    return f"B{bar:03d}.{beat:04.2f}"


def quantize_ms(t_ms: int, bpm: float, offset_ms: float, tol_ms: float = 20.0) -> tuple[int, int]:
    step = (60000.0 / bpm) / 4.0
    k = round((t_ms - offset_ms) / step)
    cand = offset_ms + k * step
    if abs(cand - t_ms) <= tol_ms:
        snapped = max(0, int(round(cand)))
        return snapped, snapped - t_ms
    return t_ms, 0


@torch.no_grad()
def generate_song_events(
    model: Mapperatorinator,
    codec: DivaV32Codec,
    y: np.ndarray,
    *,
    diff: str,
    tier: str,
    device: torch.device,
    temperature: float = 0.85,
    top_p: float = 0.90,
    lookback_frac: float = 0.20,
    lookahead_frac: float = 0.0,
    max_new_tokens: int = 600,
) -> list[DivaEvent]:
    """Autoregressive sliding-window generation with 20% lookback continuity."""
    dur_s = len(y) / float(V32_SR)
    # Round hop to an exact multiple of 10ms so window seams never accumulate sub-10ms rounding drift
    raw_hop_s = (V32_WIN_MS / 1000.0) * max(0.25, 1.0 - lookback_frac - lookahead_frac)
    hop_s = round(raw_hop_s * 100.0) / 100.0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    all_events: list[DivaEvent] = []
    win_start_s = 0.0
    win_idx = 0

    while win_start_s < dur_s - 0.5:
        win_idx += 1
        win_start_ms = win_start_s * 1000.0
        st_samp = int(round(win_start_s * V32_SR))
        frames = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
        avail = min(len(y) - st_samp, V32_WIN_SAMPLES)
        if avail > 0:
            frames[0, :avail] = y[st_samp : st_samp + avail]

        prefix = codec.encode_prefix(diff=diff, tier=tier, song_dur_s=dur_s, win_start_s=win_start_s)
        # Feed previously generated notes inside the 20% lookback overlap as prompt
        lb_end_ms = win_start_ms + V32_WIN_MS * lookback_frac
        if win_start_s > 0.0:
            lb_ev = [
                (e.hit_ms, e.btn_id, e.pos_x, e.pos_y)
                for e in all_events
                if win_start_ms <= e.hit_ms < lb_end_ms
            ]
            lb_ids = codec.encode_notes(lb_ev, win_start_ms)
            min_t_step = int(round((lb_end_ms - win_start_ms) / 10.0))
        else:
            lb_ids = []
            min_t_step = 0

        prompt_ids = prefix + lb_ids
        dec_in = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        frames_t = torch.from_numpy(frames).to(device)

        logits_proc = LogitsProcessorList([DivaGrammarLogitsProcessor(codec, len(prompt_ids), min_t_step=min_t_step)])
        do_sample = temperature > 0.05
        is_last = (win_start_s + V32_WIN_MS / 1000.0) >= dur_s
        cutoff_ms = lb_end_ms if win_start_s > 0.0 else 0.0
        keep_hi_ms = (dur_s * 1000.0) if (is_last or lookahead_frac <= 0.0) else (win_start_ms + V32_WIN_MS * (1.0 - lookahead_frac))

        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            enc_out = model.get_encoder()(frames=frames_t, return_dict=True)
            out_ids = model.generate(
                encoder_outputs=enc_out,
                decoder_input_ids=dec_in,
                max_new_tokens=max_new_tokens,
                eos_token_id=codec.eos_id,
                pad_token_id=codec.pad_id,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                top_p=top_p if do_sample else None,
                logits_processor=logits_proc,
                use_cache=True,
            )

        gen_ids = out_ids[0].tolist()[len(prompt_ids) :]
        for ev in codec.decode_tokens(gen_ids, win_start_ms):
            if cutoff_ms <= ev.hit_ms <= keep_hi_ms:
                all_events.append(ev)

        if is_last:
            break
        win_start_s += hop_s

    all_events.sort(key=lambda e: (e.hit_ms, e.btn_id))
    # Deduplicate exact duplicate (same button within 25ms)
    dedup: list[DivaEvent] = []
    for ev in all_events:
        if any(abs(ev.hit_ms - prev.hit_ms) <= 25 and ev.btn_id == prev.btn_id for prev in dedup[-4:]):
            continue
        dedup.append(ev)
    return dedup


def events_to_diva_notes(
    events: list[DivaEvent],
    *,
    bpm: float,
    offset_ms: float,
    quantize: bool,
    flying_time_ms: int,
) -> tuple[list[osu_to_diva.DivaNote], dict[str, int | float]]:
    # Group simultaneous hits (<=15ms) for chord_size
    diva_notes: list[osu_to_diva.DivaNote] = []
    n_taps = n_holds = n_slides = n_chords = n_quant = 0

    beat_len = 60000.0 / bpm
    prev_hit_ms: int | None = None
    i = 0
    while i < len(events):
        t0 = events[i].hit_ms
        j = i + 1
        while j < len(events) and (events[j].hit_ms - t0) <= 15:
            j += 1
        group = events[i:j]
        hit_ms, q_delta = quantize_ms(t0, bpm, offset_ms) if quantize else (t0, 0)
        if q_delta != 0:
            n_quant += 1
        chord_size = len(group)
        if chord_size >= 2:
            n_chords += 1
        gap_prev = (hit_ms - prev_hit_ms) if prev_hit_ms is not None else None
        prev_hit_ms = hit_ms

        hit_ticks = hit_ms * osu_to_diva.DSC_TICKS_PER_MS
        spawn_ticks = max(0, (hit_ms - flying_time_ms) * osu_to_diva.DSC_TICKS_PER_MS)
        bar_beat = format_bar_beat(hit_ms, bpm, offset_ms)

        # Prevent simultaneous chord notes from overlapping at identical (pos_x, pos_y)
        used_pos: set[tuple[int, int]] = set()
        for k_idx, ev in enumerate(group):
            px, py = ev.pos_x, ev.pos_y
            while (px, py) in used_pos:
                px = max(40_000, min(440_000, px + (28_000 if k_idx % 2 == 1 else -28_000)))
                if (px, py) in used_pos:
                    py = max(40_000, min(230_000, py + 28_000))
            used_pos.add((px, py))
            lane, sym, name, is_hold = BTN_INFO[ev.btn_id]
            btype = BTN_TO_DSC_TYPE[ev.btn_id]
            if btype in (12, 13):
                n_slides += 1
            elif is_hold:
                n_holds += 1
            else:
                n_taps += 1
            diva_notes.append(
                osu_to_diva.DivaNote(
                    hit_ms=hit_ms,
                    hit_ticks=hit_ticks,
                    spawn_ticks=spawn_ticks,
                    lane=lane,
                    orig_lane=lane,
                    button_type=btype,
                    button_symbol=sym,
                    button_name=name,
                    is_hold=is_hold,
                    hold_end_ms=(hit_ms + int(round(beat_len))) if is_hold else None,
                    hold_duration_ms=int(round(beat_len)) if is_hold else 0,
                    short_hold_degraded=False,
                    chord_size=chord_size,
                    gap_prev_ms=gap_prev,
                    stream_merged=False,
                    quantize_delta_ms=q_delta,
                    phrase_tag="V32_AR",
                    bar_beat=bar_beat,
                    pos_x=px,
                    pos_y=py,
                    angle=osu_to_diva.DEFAULT_ANGLE,
                    distance=osu_to_diva.DEFAULT_DISTANCE,
                    amplitude=osu_to_diva.DEFAULT_AMPLITUDE,
                    frequency=osu_to_diva.DEFAULT_FREQUENCY,
                )
            )
        i = j

    stats = {
        "raw_notes": len(events),
        "unique_hits": len({n.hit_ms for n in diva_notes}),
        "exported_notes": len(diva_notes),
        "taps": n_taps,
        "chords": n_chords,
        "holds_kept": n_holds,
        "slides": n_slides,
        "quantized_notes": n_quant,
        "dropped_chord_notes": 0,
        "dropped_ghost_notes": 0,
        "dropped_dense_notes": 0,
        "stream_merged_notes": 0,
        "stream_groups": 0,
        "alternated_notes": 0,
        "short_holds_degraded": 0,
        "effective_min_gap_ms": 25,
        "effective_stream_threshold_ms": round(beat_len * 0.30, 1),
        "grid_step_16th_ms": round(beat_len / 4.0, 2),
    }
    return diva_notes, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer Project DIVA .dsc using fine-tuned DIVA-V32.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--ckpt", type=Path, required=True, help="Path to best_diva_v32 directory")
    parser.add_argument("--diff", choices=["hard", "extreme", "ex_extreme"], default="extreme")
    parser.add_argument("--tier", choices=["T0", "T1", "T2"], default="T0")
    parser.add_argument("--bpm", type=float, default=120.0, help="Song BPM (for bar/beat display and optional quantization)")
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--quantize", action="store_true", help="Gently snap hits within 20ms to 1/16 beat grid")
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--lookahead-frac", type=float, default=0.0)
    parser.add_argument("--flying-time-ms", type=int, default=osu_to_diva.DEFAULT_FLYING_TIME_MS)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    audio_path = args.audio.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok = Tokenizer.from_pretrained(str(args.ckpt), local_files_only=True)
    codec = DivaV32Codec(tok)
    model = Mapperatorinator.from_pretrained(str(args.ckpt), local_files_only=True).to(device)
    model.eval()

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", str(V32_SR), "-f", "f32le", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"ffmpeg decode failed: {res.stderr.decode(errors='ignore')[:200]}")
        y = np.frombuffer(res.stdout, dtype=np.float32).copy()
    else:
        y, sr = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
        if sr != V32_SR:
            import torchaudio
            y = torchaudio.functional.resample(torch.from_numpy(y), sr, V32_SR).numpy()
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y / peak

    events = generate_song_events(
        model, codec, y.astype(np.float32),
        diff=args.diff, tier=args.tier, device=device,
        temperature=args.temperature, top_p=args.top_p,
        lookahead_frac=args.lookahead_frac,
    )
    diva_notes, stats = events_to_diva_notes(
        events, bpm=args.bpm, offset_ms=args.offset, quantize=args.quantize, flying_time_ms=args.flying_time_ms
    )

    stem_name = audio_path.stem[:36].strip() or "track"
    out_dir = (args.out_dir or (ROOT_DIR / "diva_v32_out" / stem_name)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    beatmap = osu_to_diva.ParsedBeatmap(
        title=stem_name,
        artist="DIVA-V32",
        creator="DIVA-V32",
        version=f"DIVA-V32-{args.diff}",
        circle_size=4.0,
        timing_points=[osu_to_diva.TimingPoint(offset_ms=args.offset, beat_length_ms=60000.0 / args.bpm, meter=4)],
        notes=[],
        mode=1,
    )
    dsc_path = out_dir / f"{stem_name}_diva_v32_{args.diff}.dsc"
    preview_path = out_dir / "timeline_preview.txt"
    osu_to_diva.write_dsc(diva_notes, beatmap, args.flying_time_ms, dsc_path)
    osu_to_diva.write_timeline_preview(
        diva_notes, beatmap, args.flying_time_ms, stats,
        {"no_chords": False, "chord_window": 15, "alternate_streams": False, "quantize": args.quantize, "subdivision": 4, "min_hold": 250},
        preview_path,
    )
    (out_dir / "chart_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== DIVA-V32 Inference Done ({time.time() - t0:.1f}s on {device}) ===")
    print(
        f"Notes exported : {stats['exported_notes']} "
        f"(unique_hits={stats['unique_hits']}, tap={stats['taps']}, chord={stats['chords']}, "
        f"hold={stats['holds_kept']}, slide={stats['slides']})"
    )
    print(f"DSC output     : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    print(f"Preview        : {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
