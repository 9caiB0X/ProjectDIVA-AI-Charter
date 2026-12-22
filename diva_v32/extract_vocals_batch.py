"""Batch BS-Roformer vocal extraction for Project DIVA curated dataset (T0 + T1).

Loads model_bs_roformer_ep_317_sdr_12.9755.ckpt ONCE into GPU, separates full-bandwidth
original audio from L:\\kkk\\{T0,T1} (Vocals stem only), and transcodes each vocal stem
to 16 kHz mono OGG into L:\\kkk\\diva_v32_pack\\vocals_16k\\{song_key}.ogg.
Fully resumable: skips songs whose output .ogg already exists.

Run in `mug-diffusion` conda env (where audio-separator is installed):
    python diva_v32/extract_vocals_batch.py --tiers T0 T1
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import torch
from audio_separator.separator import Separator

DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEFAULT_CACHE = Path.home() / ".cache" / "audio-separator-models"
V32_SR = 16000


def transcode_wav_to_16k_ogg(src_wav: Path, dst_ogg: Path, ffmpeg_bin: str) -> None:
    cmd = [
        ffmpeg_bin, "-y", "-v", "error",
        "-i", str(src_wav),
        "-ac", "1", "-ar", str(V32_SR),
        "-c:a", "libvorbis", "-q:a", "3",
        str(dst_ogg),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0 or not dst_ogg.is_file():
        raise RuntimeError(f"ffmpeg failed: {res.stderr.decode(errors='ignore')[:200]}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Batch extract 16kHz mono vocal stems via BS-Roformer.")
    parser.add_argument("--src-root", type=Path, default=Path(r"./data"))
    parser.add_argument("--pack-dir", type=Path, default=Path(r"./data/diva_v32_pack"))
    parser.add_argument("--tiers", nargs="+", default=["T0", "T1"])
    parser.add_argument("--song-keys-file", type=Path, default=None, help="Optional JSON list of song_keys to process")
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--max-songs", type=int, default=0)
    args = parser.parse_args()

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    out_dir = args.pack_dir / "vocals_16k"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Collect (song_key, full_bandwidth_audio_path)
    items: list[tuple[str, Path]] = []
    for tier in args.tiers:
        t_dir = args.src_root / tier
        if not t_dir.is_dir():
            continue
        for sd in sorted(p for p in t_dir.iterdir() if p.is_dir()):
            mp = sd / "meta.json"
            if not mp.is_file():
                continue
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                af = sd / meta["audio_file"]
            except Exception:
                continue
            if af.is_file():
                items.append((f"{tier}_{sd.name}", af))

    allow_keys = set(json.loads(args.song_keys_file.read_text(encoding="utf-8"))) if (args.song_keys_file and args.song_keys_file.is_file()) else None
    if allow_keys is not None:
        items = [(sk, af) for sk, af in items if sk in allow_keys]
    if args.max_songs > 0:
        items = items[: args.max_songs]

    todo = [(sk, af) for sk, af in items if not ((out_dir / f"{sk}.ogg").is_file() and (out_dir / f"{sk}.ogg").stat().st_size > 1024)]
    print(f"[VocalBatch] Tiers={args.tiers} | total={len(items)} | already_done={len(items)-len(todo)} | todo={len(todo)}", flush=True)
    if not todo:
        return 0

    use_cuda = torch.cuda.is_available()
    print(f"[VocalBatch] Loading BS-Roformer ({args.model}) on {'CUDA ' + torch.cuda.get_device_name(0) if use_cuda else 'CPU'} ...", flush=True)

    with tempfile.TemporaryDirectory(prefix="diva_roformer_") as tmp_str:
        tmp_dir = Path(tmp_str)
        sep = Separator(
            log_level=logging.WARNING,
            model_file_dir=str(DEFAULT_CACHE),
            output_dir=str(tmp_dir),
            output_format="WAV",
            output_single_stem="Vocals",
            use_autocast=use_cuda,
        )
        sep.load_model(model_filename=args.model)

        t0 = time.time()
        ok = 0
        failed = 0
        for idx, (sk, af) in enumerate(todo, start=1):
            t_song = time.time()
            dst_ogg = out_dir / f"{sk}.ogg"
            in_wav = tmp_dir / "in_stereo.wav"
            try:
                # Normalize any multi-channel (e.g. 4ch SEGA ogg) or mono input to 44.1kHz stereo WAV for BS-Roformer
                conv = subprocess.run(
                    [ffmpeg_bin, "-y", "-v", "error", "-i", str(af), "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(in_wav)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if conv.returncode != 0 or not in_wav.is_file():
                    raise RuntimeError(f"ffmpeg pre-conv failed: {conv.stderr.decode(errors='ignore')[:200]}")

                out_files = sep.separate(str(in_wav), custom_output_names={"Vocals": "v_tmp", "vocals": "v_tmp"})
                in_wav.unlink(missing_ok=True)
                wav_path = None
                for f in out_files or []:
                    p = Path(f)
                    if not p.is_absolute():
                        p = tmp_dir / p
                    if p.is_file():
                        wav_path = p
                        break
                if wav_path is None:
                    raise FileNotFoundError("no vocal output wav produced")
                transcode_wav_to_16k_ogg(wav_path, dst_ogg, ffmpeg_bin)
                wav_path.unlink(missing_ok=True)
                ok += 1
            except Exception as exc:
                failed += 1
                print(f"  [WARN] Failed {sk}: {exc}", flush=True)
                for stray in tmp_dir.glob("*.wav"):
                    stray.unlink(missing_ok=True)

            if idx <= 3 or idx % 10 == 0 or idx == len(todo):
                elapsed = time.time() - t0
                rate = elapsed / idx
                eta_min = rate * (len(todo) - idx) / 60.0
                print(
                    f"  [{idx:3d}/{len(todo)}] {sk[:40]:<40} | {time.time()-t_song:4.1f}s | "
                    f"avg={rate:4.1f}s/song | ETA={eta_min:5.1f}m | ok={ok} fail={failed}",
                    flush=True,
                )

    print(f"[VocalBatch] Done! ok={ok}, failed={failed}, total_time={(time.time()-t0)/60.0:.1f}m -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
