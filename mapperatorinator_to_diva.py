"""One-click Audio -> Mapperatorinator V32 (osu!taiko / osu!standard) -> Project DIVA Mega Mix+ .dsc pipeline.

Invokes Mapperatorinator V32 inside its isolated conda environment (`mapperatorinator`, PyTorch 2.10 + CUDA 12.8)
with HF_HUB_DISABLE_XET=1, then converts the resulting .osu chart to binary DIVA .dsc using osu_to_diva with:
  - Dominant Super Timing BPM locked into BAR_TIME_SET
  - Automatic BASS/MP3 decoder offset compensation (+20ms typical) against the source audio
  - Native osu!taiko Don/Kat phrasing (or osu!standard 2D coordinates)
"""

from __future__ import annotations

import argparse
import os
import sys
import subprocess
from pathlib import Path
from typing import Iterable

import osu_to_diva

WORKSPACE_DIR = Path(__file__).resolve().parent
MAPPER_DIR = WORKSPACE_DIR / "Mapperatorinator"
def _detect_mapper_python() -> Path:
    env_p = os.environ.get("DIVA_INFER_PYTHON", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cur = Path(sys.executable)
    for parent in (cur.parent.parent, Path.home() / "anaconda3" / "envs", Path.home() / "miniconda3" / "envs"):
        cand = parent / "mapperatorinator" / ("python.exe" if os.name == "nt" else "bin/python")
        if cand.is_file():
            return cand
    return cur


MAPPER_PYTHON = _detect_mapper_python()

GAMEMODE_MAP = {
    "taiko": 1,
    "std": 0,
    "standard": 0,
    "mania": 3,
}


def run_mapperatorinator_inference(
    audio_path: Path,
    *,
    work_out_dir: Path,
    gamemode: int = 1,
    difficulty: float = 4.2,
    year: int = 2023,
    super_timing: bool = True,
    seed: int = 42,
    manual_bpm: float | None = None,
    manual_offset: float | None = None,
) -> Path:
    """Run Mapperatorinator V32 inference.py in its isolated env and return the generated .osu path."""
    if not MAPPER_PYTHON.is_file():
        raise FileNotFoundError(f"Mapperatorinator Python not found: {MAPPER_PYTHON}")
    if not (MAPPER_DIR / "inference.py").is_file():
        raise FileNotFoundError(f"Mapperatorinator inference.py not found in: {MAPPER_DIR}")

    work_out_dir.mkdir(parents=True, exist_ok=True)
    before = set(work_out_dir.glob("*.osu"))

    audio_posix = audio_path.resolve().as_posix()
    out_posix = work_out_dir.resolve().as_posix()

    cmd = [
        str(MAPPER_PYTHON),
        "-u",
        "inference.py",
        f"audio_path='{audio_posix}'",
        f"output_path='{out_posix}'",
        f"gamemode={int(gamemode)}",
        f"difficulty={float(difficulty)}",
        f"year={int(year)}",
        f"super_timing={'true' if super_timing else 'false'}",
        f"seed={int(seed)}",
    ]
    if manual_bpm is not None:
        cmd.append(f"bpm={float(manual_bpm)}")
    if manual_offset is not None:
        cmd.append(f"offset={float(manual_offset)}")

    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    print(f"[Mapperatorinator V32] Running gamemode={gamemode}, diff={difficulty}, super_timing={super_timing}...")
    proc = subprocess.run(cmd, cwd=str(MAPPER_DIR), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Mapperatorinator inference failed with exit code {proc.returncode}")

    after = sorted(
        (p for p in work_out_dir.glob("*.osu") if p not in before),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not after:
        after = sorted(work_out_dir.glob("*.osu"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not after:
        raise FileNotFoundError(f"No .osu beatmap generated in {work_out_dir}")
    return after[0]


def convert_mapperatorinator_osu_to_diva(
    osu_path: Path,
    *,
    audio_path: Path | None,
    out_dir: Path,
    stem_name: str,
    manual_bpm: float | None = None,
    manual_offset: float | None = None,
    bpm_range: tuple[float, float] = (85.0, 195.0),
    subdivision: int = 4,
    auto_align: bool = True,
    prune_ghosts: bool = False,
    alternate_streams: bool = True,
    quantize: bool = False,
    min_hold_ms: int = 250,
    flying_time_ms: int = 500,
    center_only: bool = False,
    export_json: bool = True,
) -> tuple[Path, Path, Path | None, dict[str, object]]:
    """Convert a Mapperatorinator-generated .osu (Taiko/Std/Mania) into DIVA .dsc with exact alignment."""
    beatmap = osu_to_diva.parse_osu_file(osu_path)
    ref_onsets = (
        osu_to_diva.collect_reference_onsets_ms(audio_path)
        if audio_path is not None and audio_path.is_file()
        else None
    )

    if manual_offset is not None:
        global_shift = float(manual_offset)
    elif auto_align and ref_onsets is not None and len(ref_onsets) > 0:
        global_shift = float(osu_to_diva.estimate_auto_align_shift_ms(beatmap.notes, ref_onsets))
    else:
        global_shift = 0.0

    # Trust Mapperatorinator's dominant Super Timing BPM unless user manually overrides --bpm
    beatmap, tempo_analysis = osu_to_diva.resolve_tempo_and_offset(
        beatmap,
        audio_path=audio_path,
        manual_bpm=manual_bpm,
        global_shift_ms=global_shift,
        bpm_range=bpm_range,
        ref_onsets_ms=ref_onsets,
        prefer_osu_bpm=True,
    )

    diva_notes, eff_flying, stats = osu_to_diva.convert_notes(
        beatmap,
        no_chords=True,
        chord_window_ms=25,
        subdivision=int(subdivision),
        min_gap_ms=None,
        stream_threshold_ms=None,
        alternate_streams=bool(alternate_streams),
        quantize=bool(quantize),
        quantize_tol_ms=osu_to_diva.DEFAULT_QUANTIZE_TOL_MS,
        global_shift_ms=global_shift,
        min_hold_ms=int(min_hold_ms),
        flying_time_ms=int(flying_time_ms),
        center_only=bool(center_only),
        pos_x=osu_to_diva.DEFAULT_CENTER_X,
        pos_y=osu_to_diva.DEFAULT_CENTER_Y,
        angle=osu_to_diva.DEFAULT_ANGLE,
        distance=osu_to_diva.DEFAULT_DISTANCE,
        amplitude=osu_to_diva.DEFAULT_AMPLITUDE,
        frequency=osu_to_diva.DEFAULT_FREQUENCY,
        ref_onsets_ms=ref_onsets,
        prune_ghosts=bool(prune_ghosts),
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    mode_tag = {0: "std", 1: "taiko", 2: "ctb", 3: "mania"}.get(beatmap.mode, f"m{beatmap.mode}")
    dsc_path = out_dir / f"{stem_name}_v32_{mode_tag}.dsc"
    preview_path = out_dir / "timeline_preview.txt"
    opt_params = {
        "no_chords": True,
        "chord_window": 25,
        "subdivision": int(subdivision),
        "alternate_streams": bool(alternate_streams),
        "quantize": bool(quantize),
        "min_hold": int(min_hold_ms),
    }

    osu_to_diva.write_dsc(diva_notes, beatmap, eff_flying, dsc_path)
    osu_to_diva.write_timeline_preview(
        diva_notes,
        beatmap,
        eff_flying,
        stats,
        opt_params,
        preview_path,
        tempo_analysis=tempo_analysis,
    )

    json_path: Path | None = None
    if export_json:
        json_path = out_dir / f"{stem_name}_v32_{mode_tag}.json"
        osu_to_diva.write_json_summary(diva_notes, beatmap, eff_flying, json_path)

    summary = {
        "osu_path": str(osu_path),
        "mode": mode_tag,
        "raw_bpm": tempo_analysis.raw_bpm,
        "bpm": tempo_analysis.final_bpm,
        "global_shift_ms": global_shift,
        "exported_notes": len(diva_notes),
        "stats": stats,
    }
    return dsc_path, preview_path, json_path, summary


def generate_diva_with_mapperatorinator(
    audio_path: Path,
    *,
    out_dir: Path,
    stem_name: str | None = None,
    gamemode: int = 1,
    difficulty: float = 4.2,
    year: int = 2023,
    super_timing: bool = True,
    seed: int = 42,
    manual_bpm: float | None = None,
    manual_offset: float | None = None,
    bpm_range: tuple[float, float] = (85.0, 195.0),
    subdivision: int = 4,
    auto_align: bool = True,
    prune_ghosts: bool = False,
    alternate_streams: bool = True,
    quantize: bool = False,
    min_hold_ms: int = 250,
    flying_time_ms: int = 500,
    center_only: bool = False,
    export_json: bool = True,
) -> tuple[Path, Path, Path, Path | None, dict[str, object]]:
    """End-to-end Audio -> Mapperatorinator V32 -> DIVA .dsc returning (osu, dsc, preview, json, summary)."""
    clean_stem = (stem_name or audio_path.stem)[:36].strip() or "track"
    raw_osu_dir = out_dir / "raw_osu"
    osu_path = run_mapperatorinator_inference(
        audio_path,
        work_out_dir=raw_osu_dir,
        gamemode=gamemode,
        difficulty=difficulty,
        year=year,
        super_timing=super_timing,
        seed=seed,
        manual_bpm=manual_bpm,
        manual_offset=None,
    )
    dsc_path, preview_path, json_path, summary = convert_mapperatorinator_osu_to_diva(
        osu_path,
        audio_path=audio_path,
        out_dir=out_dir,
        stem_name=clean_stem,
        manual_bpm=manual_bpm,
        manual_offset=manual_offset,
        bpm_range=bpm_range,
        subdivision=subdivision,
        auto_align=auto_align,
        prune_ghosts=prune_ghosts,
        alternate_streams=alternate_streams,
        quantize=quantize,
        min_hold_ms=min_hold_ms,
        flying_time_ms=flying_time_ms,
        center_only=center_only,
        export_json=export_json,
    )
    return osu_path, dsc_path, preview_path, json_path, summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct Audio -> Mapperatorinator V32 (Taiko/Std) -> Project DIVA Mega Mix+ .dsc generator."
    )
    parser.add_argument("input", type=Path, help="Input audio (.mp3/.wav/.ogg) OR an already-generated .osu file")
    parser.add_argument("--audio", type=Path, default=None, help="Reference audio path when passing an existing .osu")
    parser.add_argument("-o", "--out-dir", type=Path, default=None, help="Output directory")
    parser.add_argument("--mode", choices=["taiko", "std", "mania"], default="taiko", help="Mapperatorinator mode (default: taiko)")
    parser.add_argument("--difficulty", type=float, default=4.2, help="Target star rating (default: 4.2)")
    parser.add_argument("--year", type=int, default=2023, help="Style year 2007..2024 (default: 2023)")
    parser.add_argument("--fast-timing", dest="super_timing", action="store_false", help="Use fast single-pass timing instead of 20-pass Super Timing")
    parser.set_defaults(super_timing=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bpm", type=float, default=None, help="Optional manual BPM override")
    parser.add_argument("--offset", type=float, default=None, help="Optional manual global shift in ms (default: auto-align)")
    parser.add_argument("--no-auto-align", dest="auto_align", action="store_false", help="Disable auto MP3/BASS offset compensation")
    parser.set_defaults(auto_align=True)
    parser.add_argument("--subdivision", type=int, default=4)
    parser.add_argument("--flying-time-ms", type=int, default=500)
    parser.add_argument("--center-only", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    inp = args.input.resolve()
    if not inp.is_file():
        print(f"Error: input not found: {inp}")
        return 1

    if inp.suffix.lower() == ".osu":
        stem_name = (args.audio.stem if args.audio else inp.stem)[:36].strip() or "track"
        out_dir = (args.out_dir or (inp.parent / "diva_out")).resolve()
        dsc_path, preview_path, json_path, summary = convert_mapperatorinator_osu_to_diva(
            inp,
            audio_path=args.audio.resolve() if args.audio else None,
            out_dir=out_dir,
            stem_name=stem_name,
            manual_bpm=args.bpm,
            manual_offset=args.offset,
            subdivision=args.subdivision,
            auto_align=args.auto_align,
            flying_time_ms=args.flying_time_ms,
            center_only=args.center_only,
            export_json=args.json,
        )
    else:
        stem_name = inp.stem[:36].strip() or "track"
        out_dir = (args.out_dir or (inp.parent / f"diva_v32_{args.mode}" / stem_name)).resolve()
        _, dsc_path, preview_path, json_path, summary = generate_diva_with_mapperatorinator(
            inp,
            out_dir=out_dir,
            stem_name=stem_name,
            gamemode=GAMEMODE_MAP[args.mode],
            difficulty=args.difficulty,
            year=args.year,
            super_timing=args.super_timing,
            seed=args.seed,
            manual_bpm=args.bpm,
            manual_offset=args.offset,
            subdivision=args.subdivision,
            auto_align=args.auto_align,
            flying_time_ms=args.flying_time_ms,
            center_only=args.center_only,
            export_json=args.json,
        )

    print(f"\n=== Mapperatorinator V32 ({summary['mode']}) -> DIVA Completed ===")
    print(
        f"BPM: {summary['bpm']} (raw={summary['raw_bpm']}) | auto_shift={summary['global_shift_ms']:+.1f} ms | "
        f"BAR_TIME_SET({int(round(summary['bpm']))}, 3) | notes={summary['exported_notes']}"
    )
    print(f"DSC output     : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    print(f"Preview output : {preview_path}")
    if json_path:
        print(f"JSON output    : {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
