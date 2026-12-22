"""Extract lead vocals (vocals_raw.wav -> vocals_clean.wav) and instrumental track
(inst_raw.wav) using BS-Roformer via audio-separator (GPU), followed by FFmpeg
bandpass + noise-gate filtering for clean MuG Diffusion charting.
"""

from __future__ import annotations

import argparse
import importlib.util
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

DIRECT_AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}
DEFAULT_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
ALT_MODEL = "UVR-MDX-NET-Voc_FT.onnx"
DEFAULT_MODEL_CACHE = Path.home() / ".cache" / "audio-separator-models"


def ensure_audio_separator_available() -> None:
    if importlib.util.find_spec("audio_separator") is None:
        raise RuntimeError(
            "audio-separator is not installed in the current Python environment.\n"
            "Please run with the 'mug-diffusion' conda environment:\n"
            "  conda activate mug-diffusion\n"
            "  python extract_vocals.py <audio_file>"
        )


def detect_gpu_info() -> bool:
    import torch

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[GPU] CUDA enabled: {gpu_name}")
        return True
    print("[CPU] CUDA not available, falling back to CPU.")
    return False


def prepare_audio_input(source: Path, temp_dir: Path) -> Path:
    """Pass audio directly if supported, or extract WAV from video containers via ffmpeg."""
    if source.suffix.lower() in DIRECT_AUDIO_EXTS:
        return source
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return source
    converted = temp_dir / f"{source.stem}.wav"
    print(f"[FFmpeg] Converting {source.name} -> {converted.name}")
    subprocess.run(
        [ffmpeg, "-y", "-i", str(source), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(converted)],
        check=True,
    )
    return converted


def separate_stems_roformer(
    audio_path: Path,
    *,
    track_out_dir: Path,
    model_name: str,
    model_cache_dir: Path,
    use_cuda: bool,
) -> tuple[Path, Path]:
    """Separate Vocals and Instrumental stems into vocals_raw.wav and inst_raw.wav."""
    from audio_separator.separator import Separator

    track_out_dir.mkdir(parents=True, exist_ok=True)
    model_cache_dir.mkdir(parents=True, exist_ok=True)
    raw_target = track_out_dir / "vocals_raw.wav"
    inst_target = track_out_dir / "inst_raw.wav"
    for target in (raw_target, inst_target):
        if target.exists():
            target.unlink()

    separator = Separator(
        model_file_dir=str(model_cache_dir),
        output_dir=str(track_out_dir),
        output_format="WAV",
        output_single_stem=None,
        use_autocast=use_cuda,
    )
    print(f"[audio-separator] Loading model: {model_name}")
    separator.load_model(model_filename=model_name)

    print(f"[audio-separator] Separating Vocals + Instrumental from: {audio_path.name}")
    t0 = time.perf_counter()
    output_files = separator.separate(
        str(audio_path),
        custom_output_names={
            "Vocals": "vocals_raw",
            "vocals": "vocals_raw",
            "Instrumental": "inst_raw",
            "instrumental": "inst_raw",
        },
    )
    elapsed = time.perf_counter() - t0
    print(f"[audio-separator] Separation completed in {elapsed:.2f}s")

    # Resolve any fallback filenames if a model uses non-standard stem keys
    for item in output_files or []:
        candidate = Path(item)
        if not candidate.is_absolute():
            candidate = track_out_dir / candidate
        if not candidate.is_file():
            continue
        low = candidate.name.lower()
        if not raw_target.is_file() and ("vocal" in low):
            if candidate.resolve() != raw_target.resolve():
                shutil.move(str(candidate), str(raw_target))
        elif not inst_target.is_file() and ("inst" in low or "no_vocal" in low or "other" in low):
            if candidate.resolve() != inst_target.resolve():
                shutil.move(str(candidate), str(inst_target))

    if not raw_target.is_file():
        raise FileNotFoundError(f"audio-separator finished but vocals_raw.wav was not found in {track_out_dir}")
    if not inst_target.is_file():
        raise FileNotFoundError(f"audio-separator finished but inst_raw.wav was not found in {track_out_dir}")

    return raw_target, inst_target


def clean_vocals_for_charting(
    raw_wav: Path,
    clean_wav: Path,
    *,
    highpass_hz: int,
    lowpass_hz: int,
    gate_threshold: float,
) -> Path:
    """Apply bandpass + noise gate filter via ffmpeg to suppress accompaniment bleed."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg executable was not found in PATH.")

    af_chain = (
        f"highpass=f={highpass_hz},"
        f"lowpass=f={lowpass_hz},"
        f"agate=threshold={gate_threshold}:ratio=4:attack=5:release=80"
    )
    print(f"[FFmpeg] Cleaning vocals ({af_chain}) -> {clean_wav.name}")
    t0 = time.perf_counter()
    subprocess.run(
        [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_wav),
            "-af",
            af_chain,
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            str(clean_wav),
        ],
        check=True,
    )
    elapsed = time.perf_counter() - t0
    print(f"[FFmpeg] Cleaning completed in {elapsed:.2f}s")
    return clean_wav


def extract_vocals(
    audio_path: Path,
    *,
    out_dir: Path | None = None,
    model: str = DEFAULT_MODEL,
    model_cache_dir: Path = DEFAULT_MODEL_CACHE,
    gate_threshold: float = 0.04,
    highpass_hz: int = 220,
    lowpass_hz: int = 4500,
    skip_clean: bool = False,
) -> tuple[Path, Path, Path]:
    """Run full separation + cleaning pipeline. Returns (vocals_raw, vocals_clean, inst_raw)."""
    ensure_audio_separator_available()
    use_cuda = detect_gpu_info()

    base_out = (out_dir or (audio_path.parent / "separated")).resolve()
    short_stem = audio_path.stem[:48].strip() or "track"
    track_out_dir = base_out / short_stem
    track_out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="extract_vocals_") as tmp:
        sep_input = prepare_audio_input(audio_path, Path(tmp))
        try:
            raw_wav, inst_wav = separate_stems_roformer(
                sep_input,
                track_out_dir=track_out_dir,
                model_name=model,
                model_cache_dir=model_cache_dir,
                use_cuda=use_cuda,
            )
        except Exception as exc:
            if model != ALT_MODEL:
                print(f"[WARN] Model '{model}' failed ({exc}); falling back to '{ALT_MODEL}'...")
                raw_wav, inst_wav = separate_stems_roformer(
                    sep_input,
                    track_out_dir=track_out_dir,
                    model_name=ALT_MODEL,
                    model_cache_dir=model_cache_dir,
                    use_cuda=use_cuda,
                )
            else:
                raise

    if skip_clean:
        return raw_wav, raw_wav, inst_wav

    clean_wav = track_out_dir / "vocals_clean.wav"
    clean_vocals_for_charting(
        raw_wav,
        clean_wav,
        highpass_hz=highpass_hz,
        lowpass_hz=lowpass_hz,
        gate_threshold=gate_threshold,
    )
    return raw_wav, clean_wav, inst_wav


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Separate VOCALOID lead vocals with BS-Roformer and clean bleed via FFmpeg for MuG Diffusion."
    )
    parser.add_argument("audio", type=Path, help="Path to input audio (.wav, .ogg, .mp3, .flac, .mp4, etc.)")
    parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        default=None,
        help="Output root directory (default: <audio_dir>/separated)",
    )
    parser.add_argument(
        "-n",
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"audio-separator model filename (default: {DEFAULT_MODEL}, alt: {ALT_MODEL})",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=DEFAULT_MODEL_CACHE,
        help=f"Model weight cache directory (default: {DEFAULT_MODEL_CACHE})",
    )
    parser.add_argument(
        "--gate-threshold",
        type=float,
        default=0.04,
        help="FFmpeg agate linear amplitude threshold (default: 0.04 ~= -28dB; lower to 0.02 for soft vocals)",
    )
    parser.add_argument("--highpass", type=int, default=220, help="High-pass cutoff Hz (default: 220)")
    parser.add_argument("--lowpass", type=int, default=4500, help="Low-pass cutoff Hz (default: 4500)")
    parser.add_argument("--no-clean", action="store_true", help="Skip FFmpeg bandpass/gate cleaning step")
    return parser


def main() -> int:
    args = build_arg_parser().parse_args()
    audio_path = args.audio.resolve()
    if not audio_path.is_file():
        print(f"Error: Input audio file not found: {audio_path}")
        return 1

    raw_wav, clean_wav, inst_wav = extract_vocals(
        audio_path,
        out_dir=args.out_dir,
        model=args.model,
        model_cache_dir=args.model_dir,
        gate_threshold=args.gate_threshold,
        highpass_hz=args.highpass,
        lowpass_hz=args.lowpass,
        skip_clean=args.no_clean,
    )

    print("\n" + "=" * 68)
    print("BS-Roformer 双轨分离 + 制谱清洗完成！")
    print(f"VOCALS_RAW   = {raw_wav}")
    print(f"VOCALS_CLEAN = {clean_wav}  (拖入 MuG Diffusion WebUI)")
    print(f"INST_RAW     = {inst_wav}  (用于 osu_to_diva.py 精准测算 BPM)")
    print("=" * 68)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
