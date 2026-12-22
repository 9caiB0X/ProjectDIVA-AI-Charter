"""Smart Dual-Track v3 (Pure-Vocal V32 + Quiet-Vocal Norm Switch + Local Gap Fill + Instrumental V32) -> Project DIVA .dsc.

Pipeline:
1. Separate audio into vocals_raw.wav and inst_raw.wav via BS-Roformer (extract_vocals.py).
2. Normalize vocals_raw.wav -> vocals_norm.wav via FFmpeg (highpass=85Hz + dynaudnorm) for quiet
   singing sections and local gap recovery without adding drum bleed.
3. Also build vocals_lead_mix.wav (vocals 0 dB + inst -11 dB) strictly as a dropout-recovery fallback.
4. Run/reuse Mapperatorinator V32 (gamemode=1 Taiko, locked shared BPM & offset) on:
   - vocals_raw.wav (primary pure-vocal track: preserves 00:04-00:18.2 & normal chorus precision)
   - vocals_norm.wav (used ONLY in quiet-vocal local segments where RMS < ~35% normal vocal, or >=1.0s gap fill)
   - vocals_lead_mix.wav (whole-phrase dropout fallback & >=1.0s local gap fallback)
   - inst_raw.wav (instrumental track: intro / interludes / outro, ~12ms precision)
5. Splice on the exact same unified beat grid (0ms relative phase mismatch).
6. Convert to Project DIVA .dsc via osu_to_diva (1/16 same-color stream lock + smooth DIVA layout).
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable

import librosa
import numpy as np
import soundfile as sf

import extract_vocals
import mapperatorinator_to_diva
import osu_to_diva


def _ensure_windows_env(env: dict[str, str]) -> dict[str, str]:
    home = str(Path.home())
    user = Path.home().name or "Administrator"
    env.setdefault("USERNAME", user)
    env.setdefault("USERPROFILE", home)
    env.setdefault("HOME", home)
    env.setdefault("LOCALAPPDATA", str(Path(home) / "AppData" / "Local"))
    env.setdefault("TEMP", str(Path(home) / "AppData" / "Local" / "Temp"))
    env.setdefault("TMP", str(Path(home) / "AppData" / "Local" / "Temp"))
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    return env


def normalize_vocals_ffmpeg(vocals_raw: Path, out_wav: Path) -> Path:
    """Apply gentle dynamic loudness normalization so quiet vocal sections stay clearly audible to V32."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        print("[WARN] ffmpeg not found; using vocals_raw.wav without dynamic normalization.")
        return vocals_raw
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(vocals_raw),
        "-af",
        "highpass=f=85,dynaudnorm=f=150:g=15:p=0.9:m=10",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out_wav


def build_vocal_lead_mix(vocals_wav: Path, inst_wav: Path, out_wav: Path, inst_db: float = -11.0) -> Path:
    """Build fallback mix (vocals 0 dB + attenuated inst) for dropout gap recovery."""
    v, sr_v = sf.read(str(vocals_wav), always_2d=True)
    ins, sr_i = sf.read(str(inst_wav), always_2d=True)
    if sr_v != sr_i:
        raise ValueError(f"Sample rate mismatch: vocals={sr_v}, inst={sr_i}")
    n = min(len(v), len(ins))
    gain = 10.0 ** (inst_db / 20.0)
    mix = v[:n] + ins[:n] * gain
    peak = float(np.max(np.abs(mix))) if len(mix) else 0.0
    if peak > 0.98:
        mix = mix * (0.98 / peak)
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_wav), mix.astype(np.float32), sr_v)
    return out_wav


def detect_vocal_segments_ms(
    vocals_wav: Path,
    *,
    frame_ms: float = 50.0,
    rel_threshold: float = 0.05,
    bridge_gap_ms: float = 600.0,
    min_segment_ms: float = 280.0,
    pad_ms: float = 120.0,
) -> list[tuple[int, int]]:
    """Return merged (start_ms, end_ms) vocal-active segments from vocals_raw.wav."""
    y, sr = librosa.load(str(vocals_wav), sr=22050, mono=True)
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    rms = librosa.feature.rms(y=y, frame_length=hop * 2, hop_length=hop)[0]
    if len(rms) == 0:
        return []

    p95 = float(np.percentile(rms, 95))
    thresh = max(p95 * rel_threshold, 0.006)
    active = rms >= thresh

    max_gap_frames = int(round(bridge_gap_ms / frame_ms))
    i = 0
    n = len(active)
    while i < n:
        if not active[i]:
            j = i
            while j < n and not active[j]:
                j += 1
            if i > 0 and j < n and (j - i) <= max_gap_frames:
                active[i:j] = True
            i = j
        else:
            i += 1

    segments: list[tuple[int, int]] = []
    i = 0
    while i < n:
        if active[i]:
            j = i
            while j < n and active[j]:
                j += 1
            s_ms = max(0, int(round(i * frame_ms - pad_ms)))
            e_ms = int(round(j * frame_ms + pad_ms))
            if (e_ms - s_ms) >= min_segment_ms:
                if segments and s_ms <= segments[-1][1]:
                    segments[-1] = (segments[-1][0], max(segments[-1][1], e_ms))
                else:
                    segments.append((s_ms, e_ms))
            i = j
        else:
            i += 1
    return segments


def detect_quiet_vocal_segments_ms(
    y_v: np.ndarray,
    sr: int,
    vocal_segments_ms: list[tuple[int, int]],
    *,
    frame_ms: float = 50.0,
    low_rms_ratio: float = 0.35,
    smooth_ms: float = 1000.0,
    min_quiet_ms: float = 1000.0,
    bridge_gap_ms: float = 400.0,
) -> tuple[list[tuple[int, int, float]], float]:
    """Detect local quiet vocal segments where RMS drops below ~low_rms_ratio of normal full-song vocal RMS."""
    hop = max(1, int(round(sr * frame_ms / 1000.0)))
    rms = librosa.feature.rms(y=y_v, frame_length=hop * 2, hop_length=hop)[0]
    if len(rms) == 0 or not vocal_segments_ms:
        return [], 0.0

    p95 = float(np.percentile(rms, 95))
    noise_floor = max(p95 * 0.04, 0.005)
    n_frames = len(rms)
    in_vocal = np.zeros(n_frames, dtype=bool)
    for s, e in vocal_segments_ms:
        i0 = max(0, int(round(s / frame_ms)))
        i1 = min(n_frames, int(round(e / frame_ms)) + 1)
        in_vocal[i0:i1] = True

    active_vals = rms[in_vocal & (rms >= noise_floor)]
    if len(active_vals) == 0:
        return [], 0.0
    normal_rms = float(np.median(active_vals))
    quiet_thresh = normal_rms * low_rms_ratio

    # Rolling mean over smooth_ms so brief breath dips don't trigger false quiet segments
    win_frames = max(1, int(round(smooth_ms / frame_ms)))
    kernel = np.ones(win_frames, dtype=np.float64) / win_frames
    smooth_rms = np.convolve(rms, kernel, mode="same")

    quiet_intervals: list[tuple[int, int, float]] = []
    max_gap_frames = int(round(bridge_gap_ms / frame_ms))

    for s, e in vocal_segments_ms:
        i0 = max(0, int(round(s / frame_ms)))
        i1 = min(n_frames, int(round(e / frame_ms)) + 1)
        if i1 <= i0:
            continue
        seg_active = rms[i0:i1]
        seg_active_pos = seg_active[seg_active >= noise_floor]
        if len(seg_active_pos) == 0:
            continue

        # Case A: entire vocal segment is quiet
        seg_p75 = float(np.percentile(seg_active_pos, 75))
        if seg_p75 < quiet_thresh:
            quiet_intervals.append((s, e, round(seg_p75 / normal_rms, 3)))
            continue

        # Case B: quiet sub-region inside a longer vocal segment
        q_mask = (smooth_rms[i0:i1] < quiet_thresh) & (smooth_rms[i0:i1] >= noise_floor * 0.5)
        # Bridge short gaps inside quiet mask
        idx = 0
        m = len(q_mask)
        while idx < m:
            if not q_mask[idx]:
                j = idx
                while j < m and not q_mask[j]:
                    j += 1
                if idx > 0 and j < m and (j - idx) <= max_gap_frames:
                    q_mask[idx:j] = True
                idx = j
            else:
                idx += 1

        idx = 0
        while idx < m:
            if q_mask[idx]:
                j = idx
                while j < m and q_mask[j]:
                    j += 1
                qs = max(s, int(round((i0 + idx) * frame_ms)))
                qe = min(e, int(round((i0 + j) * frame_ms)))
                if (qe - qs) >= min_quiet_ms:
                    sub_vals = rms[i0 + idx : i0 + j]
                    sub_pos = sub_vals[sub_vals >= noise_floor * 0.5]
                    if len(sub_pos) > 0:
                        sub_p75 = float(np.percentile(sub_pos, 75))
                        if sub_p75 < quiet_thresh:
                            quiet_intervals.append((qs, qe, round(sub_p75 / normal_rms, 3)))
                idx = j
            else:
                idx += 1

    return quiet_intervals, normal_rms


def is_in_segments(t_ms: int, segments: list[tuple[int, int]]) -> bool:
    for s, e in segments:
        if s <= t_ms <= e:
            return True
        if t_ms < s:
            return False
    return False


def run_v32_locked(
    audio_path: Path,
    *,
    work_out_dir: Path,
    bpm: float,
    offset: float,
    gamemode: int = 1,
    difficulty: float = 3.8,
    year: int = 2023,
    seed: int = 42,
    reuse_existing: bool = True,
) -> Path:
    """Run Mapperatorinator V32 with locked integer BPM & offset."""
    work_out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(work_out_dir.glob("*.osu"), key=lambda p: p.stat().st_mtime, reverse=True)
    if reuse_existing and existing:
        print(f"[Dual-V32] Reusing cached .osu in {work_out_dir.name}: {existing[0].name}")
        return existing[0]

    before = set(work_out_dir.glob("*.osu"))
    cmd = [
        str(mapperatorinator_to_diva.MAPPER_PYTHON),
        "-u",
        "inference.py",
        f"audio_path='{audio_path.resolve().as_posix()}'",
        f"output_path='{work_out_dir.resolve().as_posix()}'",
        f"gamemode={int(gamemode)}",
        f"difficulty={float(difficulty)}",
        f"year={int(year)}",
        "super_timing=false",
        f"bpm={int(round(bpm))}",
        f"offset={int(round(offset))}",
        f"seed={int(seed)}",
    ]
    env = _ensure_windows_env(os.environ.copy())
    print(f"[Dual-V32] Running {audio_path.name} (diff={difficulty}, locked bpm={int(round(bpm))}, offset={int(round(offset))})...")
    proc = subprocess.run(cmd, cwd=str(mapperatorinator_to_diva.MAPPER_DIR), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Mapperatorinator inference failed on {audio_path.name} (code={proc.returncode})")

    after = sorted(
        (p for p in work_out_dir.glob("*.osu") if p not in before),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not after:
        after = sorted(work_out_dir.glob("*.osu"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not after:
        raise FileNotFoundError(f"No .osu output in {work_out_dir}")
    return after[0]


def write_merged_osu(
    notes: list[osu_to_diva.OsuNote],
    out_osu: Path,
    *,
    bpm: float,
    offset_ms: float,
    version_name: str,
) -> Path:
    beat_len = 60000.0 / bpm
    lines = [
        "osu file format v14",
        "",
        "[General]",
        f"AudioFilename: {out_osu.stem}.mp3",
        "AudioLeadIn: 0",
        "PreviewTime: -1",
        "Countdown: 0",
        "SampleSet: Soft",
        "StackLeniency: 0.7",
        "Mode: 1",
        "",
        "[Metadata]",
        f"Title:{out_osu.stem}",
        "Artist:DualV32Smart",
        "Creator:MapperatorinatorV32-DualSmart",
        f"Version:{version_name}",
        "",
        "[Difficulty]",
        "HPDrainRate:5",
        "CircleSize:4",
        "OverallDifficulty:8",
        "ApproachRate:9",
        "SliderMultiplier:1.4",
        "SliderTickRate:1",
        "",
        "[TimingPoints]",
        f"{offset_ms:.3f},{beat_len:.10f},4,2,0,80,1,0",
        "",
        "[HitObjects]",
    ]
    for n in notes:
        if n.is_hold and n.end_ms > n.start_ms:
            lines.append(f"{n.raw_x},{n.raw_y},{n.start_ms},128,{n.hitsound},{n.end_ms}:0:0:0:0:")
        else:
            lines.append(f"{n.raw_x},{n.raw_y},{n.start_ms},1,{n.hitsound},0:0:0:0:")
    out_osu.parent.mkdir(parents=True, exist_ok=True)
    out_osu.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_osu


def evaluate_alignment(
    notes: list[osu_to_diva.OsuNote],
    vocal_onsets_ms: np.ndarray,
    inst_onsets_ms: np.ndarray,
    vocal_segments_ms: list[tuple[int, int]],
) -> dict[str, float]:
    v_ts = np.array([n.start_ms for n in notes if is_in_segments(n.start_ms, vocal_segments_ms)], float)
    i_ts = np.array([n.start_ms for n in notes if not is_in_segments(n.start_ms, vocal_segments_ms)], float)

    def _med_and_hit(ts: np.ndarray, ref: np.ndarray) -> tuple[float, float]:
        if len(ts) == 0 or len(ref) == 0:
            return 0.0, 0.0
        idx = np.clip(np.searchsorted(ref, ts), 1, len(ref) - 1)
        d = np.minimum(np.abs(ts - ref[idx - 1]), np.abs(ts - ref[idx]))
        return float(np.median(d)), float(np.mean(d <= 40.0) * 100.0)

    v_med, v_hit = _med_and_hit(v_ts, vocal_onsets_ms)
    i_med, i_hit = _med_and_hit(i_ts, inst_onsets_ms)
    return {
        "vocal_n": int(len(v_ts)),
        "vocal_med_ms": round(v_med, 1),
        "vocal_hit40_pct": round(v_hit, 1),
        "inst_n": int(len(i_ts)),
        "inst_med_ms": round(i_med, 1),
        "inst_hit40_pct": round(i_hit, 1),
    }


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smart Dual-Track V32 v3 (Pure-Vocal + Quiet-Norm Switch + Local Gap Fill + Inst) -> DIVA .dsc")
    parser.add_argument("audio", type=Path, help="Source full-mix audio file")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--bpm", type=float, required=True, help="Shared locked BPM (e.g. 180)")
    parser.add_argument("--offset", type=float, required=True, help="Shared locked osu! beat offset in ms (e.g. 4240)")
    parser.add_argument("--vocal-diff", type=float, default=3.8)
    parser.add_argument("--inst-diff", type=float, default=3.8)
    parser.add_argument("--quiet-rms-ratio", type=float, default=0.35, help="Switch to norm vocal when local RMS < ratio * normal vocal RMS")
    parser.add_argument("--gap-fill-ms", type=int, default=1000, help="Local vocal gap threshold for targeted gap recovery (ms)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-rerun-vocal", action="store_true", help="Ignore cached raw_pure_vocal_osu / raw_norm_vocal_osu")
    args = parser.parse_args(list(argv) if argv is not None else None)

    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        print(f"Error: audio not found: {audio_path}")
        return 1

    stem_name = audio_path.stem[:36].strip() or "track"
    out_dir = (args.out_dir or (audio_path.parent / "diva_v32_dual" / stem_name)).resolve()
    stems_dir = out_dir / "stems"
    stems_dir.mkdir(parents=True, exist_ok=True)

    vocals_raw = stems_dir / "vocals_raw.wav"
    inst_raw = stems_dir / "inst_raw.wav"
    if not (vocals_raw.is_file() and inst_raw.is_file()):
        use_cuda = extract_vocals.detect_gpu_info()
        vocals_raw, inst_raw = extract_vocals.separate_stems_roformer(
            audio_path,
            track_out_dir=stems_dir,
            model_name=extract_vocals.DEFAULT_MODEL,
            model_cache_dir=extract_vocals.DEFAULT_MODEL_CACHE,
            use_cuda=use_cuda,
        )
    else:
        print(f"[Dual-Smart-v3] Reusing cached BS-Roformer stems in {stems_dir}")

    vocals_norm = stems_dir / "vocals_norm.wav"
    if not vocals_norm.is_file():
        normalize_vocals_ffmpeg(vocals_raw, vocals_norm)

    vocals_lead_mix = stems_dir / "vocals_lead_mix.wav"
    if not vocals_lead_mix.is_file():
        build_vocal_lead_mix(vocals_raw, inst_raw, vocals_lead_mix, inst_db=-11.0)

    # Reuse all 4 cached locked-grid V32 tracks (no GPU rerun)
    pure_vocal_osu = run_v32_locked(
        vocals_raw,
        work_out_dir=out_dir / "raw_pure_vocal_osu",
        bpm=args.bpm,
        offset=args.offset,
        difficulty=args.vocal_diff,
        seed=args.seed,
        reuse_existing=not args.force_rerun_vocal,
    )
    norm_vocal_osu = run_v32_locked(
        vocals_norm,
        work_out_dir=out_dir / "raw_norm_vocal_osu",
        bpm=args.bpm,
        offset=args.offset,
        difficulty=args.vocal_diff,
        seed=args.seed,
        reuse_existing=not args.force_rerun_vocal,
    )
    mix_vocal_osu = run_v32_locked(
        vocals_lead_mix,
        work_out_dir=out_dir / "raw_vocal_osu",
        bpm=args.bpm,
        offset=args.offset,
        difficulty=args.vocal_diff,
        seed=args.seed,
        reuse_existing=True,
    )
    inst_osu = run_v32_locked(
        inst_raw,
        work_out_dir=out_dir / "raw_inst_osu",
        bpm=args.bpm,
        offset=args.offset,
        difficulty=args.inst_diff,
        seed=args.seed,
        reuse_existing=True,
    )

    # Determine unified grid shift from inst_osu vs inst_raw.wav (highest rhythmic precision)
    inst_bm = osu_to_diva.parse_osu_file(inst_osu)
    inst_ref_onsets = osu_to_diva.collect_reference_onsets_ms(inst_raw)
    if inst_ref_onsets is not None and len(inst_ref_onsets) > 0:
        unified_shift = float(osu_to_diva.estimate_auto_align_shift_ms(inst_bm.notes, inst_ref_onsets))
    else:
        unified_shift = 16.0
    print(f"[Dual-Smart-v3] Unified grid shift (from inst_raw.wav): {unified_shift:+.1f} ms")

    pure_notes, _ = osu_to_diva.shift_notes_globally(osu_to_diva.parse_osu_file(pure_vocal_osu).notes, unified_shift)
    norm_notes, _ = osu_to_diva.shift_notes_globally(osu_to_diva.parse_osu_file(norm_vocal_osu).notes, unified_shift)
    mix_notes, _ = osu_to_diva.shift_notes_globally(osu_to_diva.parse_osu_file(mix_vocal_osu).notes, unified_shift)
    inst_notes, _ = osu_to_diva.shift_notes_globally(inst_bm.notes, unified_shift)

    # Detect vocal segments, quiet vocal segments, & reference onsets
    y_v, sr = librosa.load(str(vocals_raw), sr=22050, mono=True)
    y_i, _ = librosa.load(str(inst_raw), sr=22050, mono=True)
    v_ons = np.sort(librosa.onset.onset_detect(y=y_v, sr=sr, backtrack=True, units="time") * 1000.0)
    i_ons = np.sort(librosa.onset.onset_detect(y=y_i, sr=sr, backtrack=True, units="time") * 1000.0)
    segs = detect_vocal_segments_ms(vocals_raw)
    quiet_segs_info, normal_vocal_rms = detect_quiet_vocal_segments_ms(
        y_v, sr, segs, low_rms_ratio=args.quiet_rms_ratio
    )
    print(
        f"[Dual-Smart-v3] Normal vocal RMS={normal_vocal_rms:.4f}, "
        f"quiet threshold (<{args.quiet_rms_ratio:.0%})={normal_vocal_rms * args.quiet_rms_ratio:.4f}"
    )

    picked: list[tuple[int, str, osu_to_diva.OsuNote]] = []
    whole_fb = []
    quiet_switches = []
    local_gaps = []
    pure_cnt = 0
    quiet_norm_cnt = 0
    whole_fb_cnt = 0
    gap_norm_cnt = 0
    gap_mix_cnt = 0
    inst_cnt = 0
    drop_cnt = 0

    for idx_s, (s, e) in enumerate(segs, 1):
        vo_seg = v_ons[(v_ons >= s) & (v_ons <= e)]
        pv_seg = sorted([n for n in pure_notes if s <= n.start_ms <= e], key=lambda x: x.start_ms)
        nv_seg = sorted([n for n in norm_notes if s <= n.start_ms <= e], key=lambda x: x.start_ms)
        mx_seg = sorted([n for n in mix_notes if s <= n.start_ms <= e], key=lambda x: x.start_ms)

        # Quiet sub-segments overlapping this vocal segment
        seg_quiet = [(max(s, qs), min(e, qe), ratio) for qs, qe, ratio in quiet_segs_info if qe > s and qs < e]
        seg_quiet_spans = [(qs, qe) for qs, qe, _ in seg_quiet]
        is_whole_quiet = bool(seg_quiet) and sum(qe - qs for qs, qe, _ in seg_quiet) >= 0.85 * (e - s)

        if is_whole_quiet:
            # Rule 2: Entire vocal phrase is quiet -> use raw_norm_vocal_osu (fallback to raw_vocal_osu only if norm drops out)
            if len(vo_seg) >= 3 and len(nv_seg) < max(2, int(0.45 * len(vo_seg))) and len(mx_seg) > len(nv_seg):
                whole_fb.append((idx_s, round(s / 1000, 2), round(e / 1000, 2), len(vo_seg), len(nv_seg), len(mx_seg), "quiet->mix"))
                for n in mx_seg:
                    picked.append((n.start_ms, "mix_fb", n))
                    whole_fb_cnt += 1
            else:
                quiet_switches.append((idx_s, round(s / 1000, 2), round(e / 1000, 2), seg_quiet[0][2], len(pv_seg), len(nv_seg)))
                for n in nv_seg:
                    picked.append((n.start_ms, "quiet_norm", n))
                    quiet_norm_cnt += 1
            continue

        # Rule 1: Normal vocal segment -> primary raw_pure_vocal_osu + whole-phrase fallback to raw_vocal_osu
        if len(vo_seg) >= 3 and len(pv_seg) < max(2, int(0.45 * len(vo_seg))):
            whole_fb.append((idx_s, round(s / 1000, 2), round(e / 1000, 2), len(vo_seg), len(pv_seg), len(mx_seg), "pure->mix"))
            for n in mx_seg:
                picked.append((n.start_ms, "mix_fb", n))
                whole_fb_cnt += 1
            continue

        # Keep pure_vocal outside quiet sub-spans, switch to norm_vocal inside quiet sub-spans
        seg_active_notes: list[osu_to_diva.OsuNote] = []
        for n in pv_seg:
            if not is_in_segments(n.start_ms, seg_quiet_spans):
                picked.append((n.start_ms, "pure_v32", n))
                seg_active_notes.append(n)
                pure_cnt += 1

        for qs, qe, ratio in seg_quiet:
            q_nv = [n for n in nv_seg if qs <= n.start_ms <= qe]
            q_pv = [n for n in pv_seg if qs <= n.start_ms <= qe]
            quiet_switches.append((idx_s, round(qs / 1000, 2), round(qe / 1000, 2), ratio, len(q_pv), len(q_nv)))
            for n in q_nv:
                picked.append((n.start_ms, "quiet_norm", n))
                seg_active_notes.append(n)
                quiet_norm_cnt += 1

        seg_active_notes.sort(key=lambda x: x.start_ms)

        # Rule 3: Targeted >=1.0s local gap fill where pure_vocal stalls but vocal still has onsets
        anchors = [s] + [n.start_ms for n in seg_active_notes] + [e]
        for a, b in zip(anchors, anchors[1:]):
            if (b - a) >= args.gap_fill_ms:
                gap_vo = v_ons[(v_ons >= a + 150) & (v_ons <= b - 150)]
                if len(gap_vo) >= 2:
                    nv_fill = [n for n in nv_seg if (a + 140) <= n.start_ms <= (b - 140)]
                    mx_fill = [n for n in mx_seg if (a + 140) <= n.start_ms <= (b - 140)]
                    # Prefer norm_vocal if it adequately covers vocal onsets; otherwise use raw_vocal_osu
                    if nv_fill and (len(nv_fill) >= max(1, int(0.45 * len(gap_vo))) or not mx_fill):
                        fill = nv_fill
                        fill_src = "gap_norm"
                    else:
                        fill = mx_fill
                        fill_src = "gap_mix"
                    if fill:
                        local_gaps.append((round(a / 1000, 2), round(b / 1000, 2), len(gap_vo), len(fill), fill_src))
                        for n in fill:
                            picked.append((n.start_ms, fill_src, n))
                            if fill_src == "gap_norm":
                                gap_norm_cnt += 1
                            else:
                                gap_mix_cnt += 1

    for n in inst_notes:
        if not is_in_segments(n.start_ms, segs):
            picked.append((n.start_ms, "inst", n))
            inst_cnt += 1

    picked.sort(key=lambda x: (x[0], 0 if x[1] != "inst" else 1))
    deduped: list[osu_to_diva.OsuNote] = []
    last_src = ""
    for t, src, note in picked:
        if deduped and src != last_src and (t - deduped[-1].start_ms) < 75:
            drop_cnt += 1
            continue
        deduped.append(note)
        last_src = src

    out_sub = out_dir / "v32_smart_v3"
    merged_osu = write_merged_osu(
        deduped,
        out_sub / "merged_v32_smart_v3.osu",
        bpm=args.bpm,
        offset_ms=args.offset + unified_shift,
        version_name="V32 Smart v3 (Pure + Quiet-Norm + Local-Gap-Fill + Inst)",
    )
    dsc_path, preview_path, json_path, summary = mapperatorinator_to_diva.convert_mapperatorinator_osu_to_diva(
        merged_osu,
        audio_path=audio_path,
        out_dir=out_sub,
        stem_name=f"{stem_name}_v32_smart_v3",
        manual_bpm=args.bpm,
        manual_offset=0.0,
        auto_align=False,
        export_json=True,
    )
    metrics = evaluate_alignment(deduped, v_ons, i_ons, segs)
    print("\n=== Dual-V32 Smart v3 Completed ===")
    print(f"Quiet-vocal norm switches (<{args.quiet_rms_ratio:.0%} RMS): {quiet_switches}")
    print(f"Whole-phrase fallbacks            : {whole_fb}")
    print(f"Local gap fills (>={args.gap_fill_ms/1000:.1f}s)          : {local_gaps}")
    print(
        f"Notes: {summary['exported_notes']} "
        f"(pure_v32={pure_cnt}, quiet_norm={quiet_norm_cnt}, whole_fb={whole_fb_cnt}, "
        f"gap_norm={gap_norm_cnt}, gap_mix={gap_mix_cnt}, inst={inst_cnt}, boundary_dropped={drop_cnt})"
    )
    print(
        f"Metrics: Vocal err={metrics['vocal_med_ms']}ms (hit<=40ms: {metrics['vocal_hit40_pct']}%) | "
        f"Inst err={metrics['inst_med_ms']}ms (hit<=40ms: {metrics['inst_hit40_pct']}%)"
    )
    print(f"Check 00:04-00:18.2 : {len([n for n in deduped if 4000 <= n.start_ms <= 18200])} notes")
    print(f"Check 01:17-01:22   : {[n.start_ms for n in deduped if 77000 <= n.start_ms <= 82000]}")
    print(f"Check 03:18-03:22   : {[n.start_ms for n in deduped if 198000 <= n.start_ms <= 202500]}")
    print(f"DSC output          : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
