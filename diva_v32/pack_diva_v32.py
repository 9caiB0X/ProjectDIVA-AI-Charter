"""Pack L:\\kkk curated Project DIVA songs (T0/T1/T2) into an AutoDL-ready DIVA-V32 training pack.

Extracts:
1. Full FT/MM+ DSC notes: (hit_ms, btn_id[0..11], pos_x, pos_y) with chain-slide rail deduplication.
2. 16 kHz mono OGG Vorbis audio (matching Mapperatorinator-v32's 16 kHz input, ~1.9 GB total for 1,612 songs).
3. Bundles manifest.json + audio_16k/ + diva_v32/*.py + Mapperatorinator/osuT5 + run_autodl.sh into a .tar archive.

Usage:
    python diva_v32/pack_diva_v32.py --tiers T0 T1 T2 --workers 8
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

ROOT_DIR = Path(__file__).resolve().parent.parent
for _p in (Path(__file__).resolve().parent, ROOT_DIR, ROOT_DIR / "Mapperatorinator" / "osuT5"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import diva_tokenizer
from diva_tokenizer import DSC_TYPE_TO_BTN, V32_SR


DSC_FT_HEADERS = {
    0x13122519, 0x14012316, 0x14031318, 0x14050921, 0x15021718,
    0x15122517, 0x16030121, 0x16030221, 0x17060110,
}

FT_OP_PARAMS: dict[int, int] = {
    0x00: 0, 0x01: 1, 0x02: 4, 0x03: 2, 0x04: 2, 0x05: 2, 0x06: 7, 0x07: 4, 0x08: 2, 0x09: 6,
    0x0A: 2, 0x0B: 1, 0x0C: 6, 0x0D: 2, 0x0E: 1, 0x0F: 1, 0x10: 3, 0x11: 2, 0x12: 3, 0x13: 5,
    0x14: 5, 0x15: 4, 0x16: 4, 0x17: 5, 0x18: 2, 0x19: 0, 0x1A: 2, 0x1B: 4, 0x1C: 2, 0x1D: 2,
    0x1E: 1, 0x1F: 21, 0x20: 0, 0x21: 3, 0x22: 2, 0x23: 5, 0x24: 1, 0x25: 1, 0x26: 7, 0x27: 1,
    0x28: 1, 0x29: 2, 0x2A: 1, 0x2B: 2, 0x2C: 1, 0x2D: 2, 0x2E: 3, 0x2F: 3, 0x30: 1, 0x31: 2,
    0x32: 2, 0x33: 3, 0x34: 6, 0x35: 6, 0x36: 1, 0x37: 1, 0x38: 2, 0x39: 3, 0x3A: 1, 0x3B: 2,
    0x3C: 2, 0x3D: 4, 0x3E: 4, 0x3F: 1, 0x40: 2, 0x41: 1, 0x42: 2, 0x43: 1, 0x44: 1, 0x45: 3,
    0x46: 3, 0x47: 3, 0x48: 2, 0x49: 1, 0x4A: 9, 0x4B: 3, 0x4C: 2, 0x4D: 4, 0x4E: 2, 0x4F: 3,
    0x50: 2, 0x51: 24, 0x52: 1, 0x53: 2, 0x54: 1, 0x55: 3, 0x56: 1, 0x57: 3, 0x58: 4, 0x59: 1,
    0x5A: 2, 0x5B: 6, 0x5C: 3, 0x5D: 2, 0x5E: 3, 0x5F: 3, 0x60: 4, 0x61: 1, 0x62: 1, 0x63: 3,
    0x64: 3, 0x65: 4, 0x66: 1, 0x67: 3, 0x68: 3, 0x69: 8, 0x6A: 2,
}


CHAIN_SLIDE_TYPES = {15, 16, 23, 24}
VALID_DIFFS = ("hard", "extreme", "ex_extreme")


def parse_dsc_full(dsc_bytes: bytes) -> tuple[list[list[int]], float, str]:
    """Parse FT/MM+ binary DSC into list of [hit_ms, btn_id, pos_x, pos_y], dominant_bpm, error."""
    if len(dsc_bytes) < 8:
        return [], 0.0, "file_too_small"
    header = struct.unpack_from("<I", dsc_bytes, 0)[0]
    if header not in DSC_FT_HEADERS:
        return [], 0.0, f"unsupported_header:{hex(header)}"

    n_words = (len(dsc_bytes) - 4) // 4
    words = struct.unpack_from(f"<{n_words}i", dsc_bytes, 4)

    cur_time_ms = 0.0
    music_play_ms = 0.0
    music_started = False
    flying_ms = 1000.0
    branch_mode = 0
    bpms: list[float] = []
    raw_notes: list[tuple[float, int, int, int]] = []

    i = 0
    while i < n_words:
        op = words[i]
        i += 1
        if op == 0x00:
            break
        argc = FT_OP_PARAMS.get(op)
        if argc is None or i + argc > n_words:
            return [], 0.0, f"unknown_or_truncated_op:{hex(op)}"
        args = words[i : i + argc]
        i += argc

        if op == 0x01:  # TIME
            cur_time_ms = args[0] / 100.0
        elif op == 0x19:  # MUSIC_PLAY
            if not music_started:
                music_play_ms = cur_time_ms
                music_started = True
        elif op == 0x1C:  # BAR_TIME_SET(bpm, beats_minus_1)
            bpm = float(args[0])
            beats = max(1, int(args[1]) + 1)
            if 40.0 <= bpm <= 360.0:
                bpms.append(bpm)
                flying_ms = (60000.0 / bpm) * beats
        elif op == 0x3A:  # TARGET_FLYING_TIME(ms)
            if 100 <= args[0] <= 10000:
                flying_ms = float(args[0])
        elif op == 0x41:  # PV_BRANCH_MODE
            branch_mode = int(args[0])
        elif op == 0x06:  # TARGET(type, pos_x, pos_y, angle, distance, amplitude, frequency)
            if branch_mode != 1:
                ntype = int(args[0])
                if ntype not in DSC_TYPE_TO_BTN:
                    continue
                hit_ms = (cur_time_ms - music_play_ms) + flying_ms
                if hit_ms >= -50.0:
                    pos_x = max(0, min(480_000, int(args[1])))
                    pos_y = max(0, min(270_000, int(args[2])))
                    raw_notes.append((max(0.0, hit_ms), ntype, pos_x, pos_y))

    raw_notes.sort(key=lambda x: (x[0], x[1]))

    # Filter chain-slide continuation rail sub-pieces (<= 140 ms of previous same-type chain slide)
    last_chain_t: dict[int, float] = {}
    notes_out: list[list[int]] = []
    for t_ms, ntype, px, py in raw_notes:
        if ntype in CHAIN_SLIDE_TYPES:
            prev_ct = last_chain_t.get(ntype)
            last_chain_t[ntype] = t_ms
            if prev_ct is not None and (t_ms - prev_ct) <= 140.0:
                continue
        notes_out.append([int(round(t_ms)), DSC_TYPE_TO_BTN[ntype], px, py])

    dom_bpm = float(np.median(bpms)) if bpms else 0.0
    return notes_out, dom_bpm, ""


def transcode_16k_ogg(src_audio: Path, dst_ogg: Path, ffmpeg_bin: str | None) -> float:
    """Convert audio to 16 kHz mono OGG Vorbis. Returns duration in seconds."""
    if not dst_ogg.is_file() or dst_ogg.stat().st_size < 1024:
        if ffmpeg_bin:
            cmd = [
                ffmpeg_bin, "-y", "-v", "error",
                "-i", str(src_audio),
                "-ac", "1", "-ar", str(V32_SR),
                "-c:a", "libvorbis", "-q:a", "3",
                str(dst_ogg),
            ]
            res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if res.returncode != 0 or not dst_ogg.is_file():
                raise RuntimeError(f"ffmpeg failed: {res.stderr.decode(errors='ignore')[:200]}")
        else:
            import librosa
            y, _ = librosa.load(str(src_audio), sr=V32_SR, mono=True)
            sf.write(str(dst_ogg), y.astype(np.float32), V32_SR, format="OGG", subtype="VORBIS")
    info = sf.info(str(dst_ogg))
    return float(info.duration)


def process_song_dir(task: tuple[str, str, str, str | None]) -> dict[str, Any] | None:
    tier, song_dir_str, audio_out_str, ffmpeg_bin = task
    song_dir = Path(song_dir_str)
    audio_out_dir = Path(audio_out_str)
    meta_path = song_dir / "meta.json"
    if not meta_path.is_file():
        return None
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        audio_rel = meta.get("audio_file")
        if not audio_rel:
            return None
    except Exception:
        return None
    src_audio = song_dir / audio_rel
    if not src_audio.is_file():
        return None

    song_key = f"{tier}_{song_dir.name}"
    dst_ogg = audio_out_dir / f"{song_key}.ogg"
    try:
        dur_s = transcode_16k_ogg(src_audio, dst_ogg, ffmpeg_bin)
        if dur_s < 10.0:
            return None
    except Exception as exc:
        print(f"[WARN] Audio failed {song_key}: {exc}")
        return None

    charts_out = []
    for diff_name, ch_info in meta.get("charts", {}).items():
        if diff_name not in VALID_DIFFS:
            continue
        dsc_path = song_dir / ch_info["dsc_file"]
        if not dsc_path.is_file():
            continue
        notes, dsc_bpm, err = parse_dsc_full(dsc_path.read_bytes())
        if err or len(notes) < 50:
            continue
        charts_out.append({
            "diff": diff_name,
            "bpm": dsc_bpm or float(meta.get("bpm", 0.0)),
            "notes": notes,  # [[hit_ms, btn_id, pos_x, pos_y], ...]
        })

    if not charts_out:
        return None

    return {
        "song_key": song_key,
        "tier": tier,
        "pv_id": meta.get("pv_id", ""),
        "song_name": meta.get("song_name", song_dir.name),
        "bpm": float(meta.get("bpm", 0.0)),
        "duration_s": round(dur_s, 3),
        "audio_file": f"audio_16k/{dst_ogg.name}",
        "charts": charts_out,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Pack DIVA T0/T1/T2 dataset for DIVA-V32 AutoDL training.")
    parser.add_argument("--src-root", type=Path, default=Path(r"./data"))
    parser.add_argument("--tiers", nargs="+", default=["T0", "T1", "T2"])
    parser.add_argument("--out-dir", type=Path, default=Path(r"./data/diva_v32_pack"))
    parser.add_argument("--tar-path", type=Path, default=Path(r"./data/diva_v32_pack.tar"))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-songs", type=int, default=0, help="Debug limit (0=all)")
    parser.add_argument("--no-tar", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    ffmpeg_bin = shutil.which("ffmpeg")
    print(f"[Pack-V32] ffmpeg={ffmpeg_bin or 'None (using librosa+soundfile)'}")

    audio_out_dir = args.out_dir / "audio_16k"
    audio_out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str, str, str | None]] = []
    for tier in args.tiers:
        t_dir = args.src_root / tier
        if not t_dir.is_dir():
            print(f"[WARN] Missing tier dir: {t_dir}")
            continue
        for sd in sorted(p for p in t_dir.iterdir() if p.is_dir()):
            tasks.append((tier, str(sd), str(audio_out_dir), ffmpeg_bin))
    if args.max_songs > 0:
        tasks = tasks[: args.max_songs]

    print(f"[Pack-V32] Processing {len(tasks)} songs ({args.tiers}) with {args.workers} workers ...")
    entries: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_song_dir, t): t[1] for t in tasks}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            try:
                res = fut.result()
            except Exception as exc:
                print(f"[WARN] Worker error on {futs[fut]}: {exc}")
                res = None
            if res is not None:
                entries.append(res)
            done += 1
            if done % 100 == 0 or done == len(tasks):
                print(f"  packed {done}/{len(tasks)} songs ({time.time() - t0:.1f}s)")

    entries.sort(key=lambda e: e["song_key"])
    manifest = {
        "sr": V32_SR,
        "tiers": args.tiers,
        "num_songs": len(entries),
        "num_charts": sum(len(e["charts"]) for e in entries),
        "num_notes": sum(len(c["notes"]) for e in entries for c in e["charts"]),
        "songs": entries,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    # Copy diva_v32 scripts + minimal Mapperatorinator/osuT5 package into the pack so AutoDL is 100% self-contained
    code_dst = args.out_dir / "diva_v32"
    code_dst.mkdir(parents=True, exist_ok=True)
    for pyf in (ROOT_DIR / "diva_v32").glob("*"):
        if pyf.is_file() and pyf.suffix in (".py", ".sh", ".md", ".txt"):
            shutil.copy2(pyf, code_dst / pyf.name)
    if (code_dst / "run_autodl.sh").is_file():
        shutil.copy2(code_dst / "run_autodl.sh", args.out_dir / "run_autodl.sh")

    osut5_src = ROOT_DIR / "Mapperatorinator" / "osuT5" / "osuT5"
    osut5_dst = args.out_dir / "osuT5"
    if osut5_src.is_dir():
        if osut5_dst.exists():
            shutil.rmtree(osut5_dst)
        shutil.copytree(osut5_src, osut5_dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    total_bytes = sum(p.stat().st_size for p in args.out_dir.rglob("*") if p.is_file())
    print(
        f"[Pack-V32] Ready: {manifest['num_songs']} songs, {manifest['num_charts']} charts, "
        f"{manifest['num_notes']:,} notes ({total_bytes / 1e9:.2f} GB) in {time.time() - t0:.1f}s"
    )

    if not args.no_tar:
        print(f"[Pack-V32] Bundling into {args.tar_path} ...")
        with tarfile.open(args.tar_path, "w") as tf:
            tf.add(args.out_dir, arcname=args.out_dir.name)
        print(f"[Pack-V32] Archive ready: {args.tar_path} ({args.tar_path.stat().st_size / 1e9:.2f} GB)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
