"""Gradio drag-and-drop GUI for Project DIVA Mega Mix+ / Comfy Studio charting:
- Mode 1 (Recommended): Audio -> Mapperatorinator V32 (osu!taiko / osu!standard) -> Auto-Aligned DIVA .dsc
- Mode 2: Audio -> BS-Roformer -> SOME Singing-Oriented MIDI -> DIVA .dsc
- Mode 3: Audio -> BS-Roformer vocal/instrumental separation & FFmpeg cleaning
- Direct .osu / .osz (Taiko / Standard / Mania) -> DIVA .dsc conversion
"""

from __future__ import annotations

import json
import os
import sys
import socket
import subprocess
from pathlib import Path

import gradio as gr

import diva_mod_builder
import diva_ui_i18n as i18n
import extract_vocals
import mapperatorinator_to_diva
import osu_to_diva
import vocal_to_diva

ROOT_DIR = Path(__file__).resolve().parent
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma", ".mp4", ".mkv", ".mov"}
VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}
CHART_EXTS = {".osu", ".osz"}
DEFAULT_OUT_DIR = ROOT_DIR / "gui_output"
def _detect_infer_python() -> Path:
    env_p = os.environ.get("DIVA_INFER_PYTHON", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    cur = Path(sys.executable)
    # Stay strictly inside project .venv or any self-contained env that already has inference deps
    try:
        if Path(sys.prefix).resolve() == (ROOT_DIR / ".venv").resolve():
            return cur
        import importlib.util
        if importlib.util.find_spec("transformers") is not None and importlib.util.find_spec("nnAudio") is not None:
            return cur
    except Exception:
        pass
    # Split-env fallback: check sibling conda env named 'mapperatorinator'
    for parent in (cur.parent.parent, Path.home() / "anaconda3" / "envs", Path.home() / "miniconda3" / "envs"):
        cand = parent / "mapperatorinator" / ("python.exe" if os.name == "nt" else "bin/python")
        if cand.is_file():
            return cand
    return cur


MAPPERATORINATOR_PYTHON = _detect_infer_python()

MOD_PACK_MODES = i18n.build_bilingual_map(i18n.MOD_PACK_PAIRS)
MOD_VIDEO_BITRATES = i18n.build_bilingual_map(i18n.MOD_BITRATE_PAIRS)
LYRIC_ALIGN_LANGS = i18n.build_bilingual_map(i18n.LYRIC_LANG_PAIRS)
LYRIC_ALIGN_MODELS = i18n.build_bilingual_map(i18n.LYRIC_MODEL_PAIRS)

MODE_DIVA_SEGA = i18n.MODE_DIVA_SEGA
MODE_MAPPERATORINATOR = i18n.MODE_MAPPERATORINATOR
MODE_SOME_MIDI = i18n.MODE_SOME_MIDI
MODE_SEPARATE_ONLY = i18n.MODE_SEPARATE_ONLY

def _auto_extract_weight_zips(root: Path) -> None:
    """If the user dropped DIVA_AI_weights_*.zip directly into the repo folder (without unzipping),
    automatically extract them cleanly into `root` on startup!"""
    import zipfile
    cand_zips: list[Path] = []
    for folder in (root, root / "diva_v32", root / "diva_v32" / "checkpoints"):
        if folder.is_dir():
            cand_zips.extend(sorted(folder.glob("DIVA_AI_weights_*.zip")))
    for zp in cand_zips:
        try:
            with zipfile.ZipFile(zp, "r") as zf:
                names = zf.namelist()
                if not any("checkpoints/" in n for n in names):
                    continue
                # Skip if all files already exist
                if all((root / n).is_file() for n in names if not n.endswith("/")):
                    continue
                print(f"[AutoSetup] 检测到权重压缩包 {zp.name}，正在自动解压到项目目录...")
                zf.extractall(root)
                print(f"[AutoSetup] 已自动解压完成: {zp.name}")
        except Exception as exc:
            print(f"[AutoSetup] 自动解压 {zp.name} 失败: {exc}")


def _find_rhythm_ckpt(root: Path, variant_hint: str) -> Path:
    """Find Stage-1 checkpoint even if user extracted the zip into an extra nested subfolder."""
    default_p = root / "diva_v32" / "checkpoints" / variant_hint / "best_rhythm_v32"
    if (default_p / "model.safetensors").is_file() or (default_p / "pytorch_model.bin").is_file():
        return default_p
    skip_dirs = {".git", ".venv", "venv", "gui_output", "Mapperatorinator", "SOME", "__pycache__"}
    hits: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        rel_depth = len(Path(dirpath).relative_to(root).parts)
        if rel_depth > 6:
            dirnames[:] = []
            continue
        if ("model.safetensors" in filenames or "pytorch_model.bin" in filenames) and "vocal_adapter.pt" in filenames:
            hits.append(Path(dirpath))
    for h in hits:
        if variant_hint.lower() in str(h).lower():
            return h
    return hits[0] if (hits and variant_hint == "rhythm_dual_v2_final") else default_p


def _find_layout_ckpt(root: Path) -> Path:
    """Find Stage-2 SEGA T0 layout checkpoint even if nested inside an extracted zip folder."""
    default_p = root / "diva_v32" / "checkpoints" / "layout_t0_v1" / "best_layout_t0.pt"
    if default_p.is_file():
        return default_p
    skip_dirs = {".git", ".venv", "venv", "gui_output", "Mapperatorinator", "SOME", "__pycache__"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip_dirs]
        rel_depth = len(Path(dirpath).relative_to(root).parts)
        if rel_depth > 6:
            dirnames[:] = []
            continue
        if "best_layout_t0.pt" in filenames:
            return Path(dirpath) / "best_layout_t0.pt"
    return default_p


_auto_extract_weight_zips(ROOT_DIR)

DIVA_RHYTHM_PROFILES = i18n.build_bilingual_map(
    i18n.DIVA_RHYTHM_PAIRS,
    value_fn=lambda folder: _find_rhythm_ckpt(ROOT_DIR, folder),
)
DIVA_SLIDE_MODES = i18n.build_bilingual_map(i18n.DIVA_SLIDE_PAIRS)
DIVA_SENSITIVITY_MODES = i18n.build_bilingual_map(i18n.DIVA_SENSITIVITY_PAIRS)
DIVA_STEM_MODES = i18n.build_bilingual_map(i18n.DIVA_STEM_PAIRS)
DIVA_LAYOUT_CKPT = _find_layout_ckpt(ROOT_DIR)

MAPPER_MODE_CHOICES = i18n.build_bilingual_map(i18n.MAPPER_MODE_PAIRS)


def find_available_port(start_port: int = 7861, max_tries: int = 20) -> int:
    for port in range(start_port, start_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            if sock.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return start_port


def open_folder(folder_path: str) -> str:
    target = Path(folder_path.strip() or DEFAULT_OUT_DIR)
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(target))
    else:
        subprocess.Popen(["xdg-open", str(target)])
    return f"已打开目录: {target}"


def inspect_uploaded_files(files: list | None, audio_mode: str = MODE_DIVA_SEGA) -> str:
    audio_mode = i18n.resolve_audio_mode(audio_mode)
    if not files:
        return "等待拖入文件（支持 .mp3/.wav/.ogg/.flac/.mp4 音频 或 .osu/.osz 谱面，可同时拖入多个）"
    lines = []
    for f in files:
        p = Path(f.name)
        ext = p.suffix.lower()
        if ext in AUDIO_EXTS:
            if audio_mode == MODE_DIVA_SEGA:
                tag = "音频 -> BS-Roformer 双轨采音 + SEGA官方T0排键 -> DIVA .dsc"
            elif audio_mode == MODE_MAPPERATORINATOR:
                tag = "音频 -> Mapperatorinator V32 出谱 + 自动校准偏移 -> DIVA .dsc"
            elif audio_mode == MODE_SOME_MIDI:
                tag = "音频 -> BS-Roformer 分离 + SOME 歌声转MIDI直出 DIVA .dsc"
            else:
                tag = "音频 -> BS-Roformer 人声/伴奏分离 + FFmpeg 清洗"
        elif ext in CHART_EXTS:
            tag = "谱面 -> 自动识别 Taiko/Std/Mania 并转换为 DIVA .dsc"
        else:
            tag = f"未识别后缀 ({ext})"
        lines.append(f"- {p.name}  [{tag}]")
    return "\n".join(lines)


def run_diva_sega_pipeline(
    audio_path: Path,
    *,
    out_dir: Path,
    rhythm_ckpt: Path,
    layout_ckpt: Path,
    diff: str,
    slide_mode: str,
    ensemble: int,
    min_votes: int,
    inst_min_votes: int,
    chord_bias: float,
    slide_bias: float,
    reuse_stage1: bool,
    seed: int,
    manual_bpm: float | None,
    manual_offset: float | None,
    flying_time_ms: int,
    stem_mode: str = "auto",
    custom_vocal_path: Path | None = None,
    custom_inst_path: Path | None = None,
) -> tuple[Path, Path, Path, dict]:
    """Invoke diva_v32/infer_diva_full.py inside the mapperatorinator conda environment."""
    if not MAPPERATORINATOR_PYTHON.is_file():
        raise FileNotFoundError(f"未找到 mapperatorinator 环境 Python: {MAPPERATORINATOR_PYTHON}")
    script = ROOT_DIR / "diva_v32" / "infer_diva_full.py"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(MAPPERATORINATOR_PYTHON),
        "-u",
        str(script),
        str(audio_path),
        "--rhythm-ckpt", str(rhythm_ckpt),
        "--layout-ckpt", str(layout_ckpt),
        "--stem-mode", str(stem_mode),
        "--diff", diff,
        "--slide-mode", slide_mode,
        "--ensemble", str(int(ensemble)),
        "--min-votes", str(int(min_votes)),
        "--inst-min-votes", str(int(inst_min_votes)),
        "--chord-bias", f"{float(chord_bias):.2f}",
        "--slide-bias", f"{float(slide_bias):.2f}",
        "--flying-time-ms", str(int(flying_time_ms)),
        "--seed", str(int(seed)),
        "--out-dir", str(out_dir),
    ]
    if custom_vocal_path is not None and custom_vocal_path.is_file():
        cmd.extend(["--vocal-path", str(custom_vocal_path)])
    if custom_inst_path is not None and custom_inst_path.is_file():
        cmd.extend(["--inst-path", str(custom_inst_path)])
    if manual_bpm is not None and manual_bpm > 0:
        cmd.extend(["--bpm", f"{float(manual_bpm):.3f}"])
    if manual_offset is not None and manual_offset > 0:
        cmd.extend(["--offset", f"{float(manual_offset):.2f}"])

    cached_hits = out_dir / "stage1_hits.json"
    if reuse_stage1 and cached_hits.is_file():
        cmd.extend(["--reuse-hits", str(cached_hits)])

    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # Stream output line-by-line to BOTH console and pipeline.log in real time (never 0 bytes even if interrupted!)
    log_path = out_dir / "pipeline.log"
    stamp = __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    captured_lines: list[str] = []
    with log_path.open("a", encoding="utf-8") as lf:
        lf.write(f"\n===== [{stamp}] {audio_path.name} (running...) =====\nCMD: {' '.join(cmd)}\n")
        lf.flush()
        proc = subprocess.Popen(
            cmd,
            cwd=str(ROOT_DIR),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            captured_lines.append(line)
            lf.write(line)
            lf.flush()
            try:
                print(line, end="", flush=True)
            except Exception:
                pass
        rc = proc.wait()
        lf.write(f"===== [exit={rc}] =====\n")
        lf.flush()
    full_stdout = "".join(captured_lines)

    if rc != 0:
        raise RuntimeError(f"DIVA-AI 制谱执行失败 (exit={rc}，完整日志见 {log_path}):\n{full_stdout[-1200:]}")

    short_stem = audio_path.stem[:36].strip() or "track"
    dsc_path = out_dir / f"{short_stem}_sega_{diff}.dsc"
    preview_path = out_dir / "timeline_preview.txt"
    summary_path = out_dir / "chart_summary.json"
    if not dsc_path.is_file():
        dscs = sorted(out_dir.glob("*.dsc"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not dscs:
            raise FileNotFoundError(f"未找到生成的 .dsc 文件:\n{full_stdout[-800:]}")
        dsc_path = dscs[0]
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    hist_log = DEFAULT_OUT_DIR / "history.log"
    hist_log.parent.mkdir(parents=True, exist_ok=True)
    with hist_log.open("a", encoding="utf-8") as hf:
        hf.write(
            f"[{stamp}] {audio_path.name} | diff={diff}/{slide_mode} | vote={min_votes}/{ensemble} | "
            f"total={summary.get('total_time_s')}s (stage2={summary.get('stage2_time_s')}s) | "
            f"bpm={summary.get('detected_bpm')} hits={summary.get('locked_beat_events')}\n"
        )
    return dsc_path, preview_path, summary_path, summary


def _parse_optional_float(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    return float(s)


def run_pipeline(
    files: list | None,
    audio_mode: str,
    out_dir_str: str,
    # DIVA-AI Stage-1 + Stage-2 SEGA T0 options
    diva_rhythm_label: str,
    diva_sensitivity_label: str,
    diva_slide_label: str,
    diva_chord_bias: float,
    diva_slide_bias: float,
    diva_reuse_stage1: bool,
    diva_auto_dual_diff: bool,
    diva_seed: int,
    diva_stem_mode_label: str,
    diva_custom_vocal_file,
    diva_custom_inst_file,
    # Mapperatorinator V32 options
    mapper_gamemode_label: str,
    mapper_difficulty: float,
    mapper_super_timing: bool,
    mapper_auto_align: bool,
    mapper_year: int,
    mapper_seed: int,
    # Shared tempo & output options
    manual_bpm_str: str,
    manual_offset_str: str,
    bpm_min: float,
    bpm_max: float,
    subdivision: int,
    flying_time_ms: int,
    center_only: bool,
    export_json: bool,
    # SOME & Separation options
    sep_model: str,
    gate_threshold: float,
    enable_clean: bool,
    include_interludes: bool,
    melodic_layout: bool,
    midi_quantize: bool,
    midi_alternate: bool,
    min_vocal_note_ms: int,
    interlude_delta: float,
    midi_min_hold: int,
    # Direct .osu / .osz conversion options
    diff_filter: str,
    convert_all_diffs: bool,
    osu_auto_align: bool,
    osu_prune_ghosts: bool,
    no_chords: bool,
    alternate_streams: bool,
    quantize: bool,
    chord_window: int,
    min_gap: int,
    stream_threshold: int,
    min_hold: int,
):
    audio_mode = i18n.resolve_audio_mode(audio_mode)
    custom_voc_p = Path(diva_custom_vocal_file.name) if (diva_custom_vocal_file is not None and getattr(diva_custom_vocal_file, "name", None)) else None
    custom_inst_p = Path(diva_custom_inst_file.name) if (diva_custom_inst_file is not None and getattr(diva_custom_inst_file, "name", None)) else None
    had_main_files = bool(files)

    if not files:
        # Allow running DIVA-AI directly when user only dropped stem files into the stem-assist panel!
        if audio_mode == MODE_DIVA_SEGA and (custom_voc_p is not None or custom_inst_p is not None):
            fallback_p = custom_voc_p or custom_inst_p
            files = [type("_F", (), {"name": str(fallback_p)})()]
        else:
            return (
                "请先拖入至少一个音频文件（.mp3/.wav/.ogg/.mp4）或谱面文件（.osu/.osz）。",
                None,
                "",
                [],
                "",
                {},
            )

    out_root = Path(out_dir_str.strip() or DEFAULT_OUT_DIR).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    audio_files: list[Path] = []
    chart_files: list[Path] = []
    ignored_files: list[Path] = []

    for f in files:
        p = Path(f.name)
        ext = p.suffix.lower()
        if ext in AUDIO_EXTS:
            audio_files.append(p)
        elif ext in CHART_EXTS:
            chart_files.append(p)
        else:
            ignored_files.append(p)

    logs: list[str] = [f"输出根目录: {out_root}"]
    if ignored_files:
        logs.append("已忽略不支持的文件: " + ", ".join(p.name for p in ignored_files))

    manual_bpm = _parse_optional_float(manual_bpm_str)
    manual_offset = _parse_optional_float(manual_offset_str)
    bpm_range = (float(bpm_min), float(bpm_max))

    latest_vocals_path: str | None = None
    latest_ref_audio: Path | None = None
    latest_artifact_state: dict[str, object] = {}
    vocals_paths: list[str] = []
    chart_downloads: list[str] = []
    audio_downloads: list[str] = []
    preview_text = ""

    # 1. Process dropped audio files
    if audio_files:
        for audio_path in audio_files:
            short_stem = audio_path.stem[:36].strip() or "track"
            latest_ref_audio = audio_path.resolve()

            if audio_mode == MODE_DIVA_SEGA:
                rhythm_ckpt = DIVA_RHYTHM_PROFILES.get(
                    diva_rhythm_label,
                    next(iter(DIVA_RHYTHM_PROFILES.values())),
                )
                has_rhythm_weights = rhythm_ckpt.is_dir() and (
                    (rhythm_ckpt / "model.safetensors").is_file() or (rhythm_ckpt / "pytorch_model.bin").is_file()
                )
                if not has_rhythm_weights:
                    if "t0ft" in str(rhythm_ckpt).lower():
                        miss_msg = (
                            "当前选择的「经典官方精修 v2_t0ft」属于可选扩展权重，本地尚未安装。"
                            "请从 GitHub Releases 下载 DIVA_AI_weights_t0ft_optional.zip 放入项目根目录后重启工作台，"
                            "或在一阶段采音底座切换回「全能高速版 v2_final」。"
                        )
                    else:
                        miss_msg = (
                            f"未找到一阶段采音模型权重（{rhythm_ckpt}）。"
                            "请从 GitHub Releases 下载 DIVA_AI_weights_core.zip 直接放入项目根目录后重启工作台。"
                        )
                    gr.Warning(miss_msg)
                    logs.append(f"\n[缺少模型权重] {miss_msg}")
                    continue
                if not DIVA_LAYOUT_CKPT.is_file():
                    miss_msg = (
                        f"未找到二阶段排键模型权重（{DIVA_LAYOUT_CKPT}）。"
                        "请从 GitHub Releases 下载 DIVA_AI_weights_core.zip 直接放入项目根目录后重启工作台。"
                    )
                    gr.Warning(miss_msg)
                    logs.append(f"\n[缺少模型权重] {miss_msg}")
                    continue
                diff_key, slide_mode_key = DIVA_SLIDE_MODES.get(diva_slide_label, ("extreme", "off"))
                ens_n, min_v, inst_v = DIVA_SENSITIVITY_MODES.get(diva_sensitivity_label, (5, 2, 3))
                stem_mode_key = DIVA_STEM_MODES.get(diva_stem_mode_label, "auto")
                # Smart auto-routing when user left mode on "auto" but provided custom stem(s)
                if stem_mode_key == "auto":
                    if custom_voc_p is not None and custom_inst_p is not None:
                        stem_mode_key = "custom_pair"
                    elif custom_voc_p is not None:
                        stem_mode_key = "custom_pair" if had_main_files else "vocal_only"
                    elif custom_inst_p is not None:
                        stem_mode_key = "mix_plus_inst" if had_main_files else "inst_only"

                # Silent video pre-check before separation/inference
                uses_custom_only = (
                    (stem_mode_key == "custom_pair" and custom_voc_p is not None and custom_inst_p is not None)
                    or (stem_mode_key == "vocal_only" and custom_voc_p is not None)
                    or (stem_mode_key == "inst_only" and custom_inst_p is not None)
                )
                if not uses_custom_only and audio_path.suffix.lower() in VIDEO_EXTS:
                    if diva_mod_builder.probe_media_has_audio(audio_path) is False:
                        gr.Warning(f"{audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                        logs.append(f"\n[提示/跳过] {audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                        continue

                diva_out_dir = out_root / "diva_ai_sega" / short_stem
                reuse_tag = "复用一阶段(约15s极速重排)" if (diva_reuse_stage1 and (diva_out_dir / "stage1_hits.json").is_file()) else f"完整一+二阶段(分轨={stem_mode_key},投票={min_v}/{ens_n})"
                logs.append(
                    f"\n[DIVA-AI 专属二阶段] 开始处理: {audio_path.name} "
                    f"({reuse_tag}, 模式={diff_key}/{slide_mode_key}, chord_bias={diva_chord_bias:+.2f})"
                )
                dsc_path, preview_path, summary_path, summary = run_diva_sega_pipeline(
                    audio_path,
                    out_dir=diva_out_dir,
                    rhythm_ckpt=rhythm_ckpt,
                    layout_ckpt=DIVA_LAYOUT_CKPT,
                    diff=diff_key,
                    slide_mode=slide_mode_key,
                    ensemble=ens_n,
                    min_votes=min_v,
                    inst_min_votes=inst_v,
                    chord_bias=float(diva_chord_bias),
                    slide_bias=float(diva_slide_bias),
                    reuse_stage1=bool(diva_reuse_stage1),
                    seed=int(diva_seed),
                    manual_bpm=manual_bpm,
                    manual_offset=manual_offset,
                    flying_time_ms=int(flying_time_ms),
                    stem_mode=stem_mode_key,
                    custom_vocal_path=custom_voc_p,
                    custom_inst_path=custom_inst_p,
                )
                if not preview_text and preview_path.is_file():
                    all_lines = preview_path.read_text(encoding="utf-8").splitlines()
                    preview_text = "\n".join(all_lines[:55])
                    if len(all_lines) > 55:
                        preview_text += f"\n... (共 {len(all_lines)} 行，完整内容请下载或打开 timeline_preview.txt)"

                chart_downloads.extend([str(dsc_path), str(preview_path)])
                if export_json and summary_path.is_file():
                    chart_downloads.append(str(summary_path))
                cached_voc_off = diva_out_dir / f"{short_stem}_vocals_offvocal_16k.ogg"
                cached_voc = cached_voc_off if cached_voc_off.is_file() else (diva_out_dir / f"{short_stem}_vocals_16k.ogg")
                if cached_voc.is_file():
                    latest_vocals_path = str(cached_voc)
                    vocals_paths.append(str(cached_voc))

                ov_info = summary.get("offvocal_info") or {}
                ov_line = (
                    f"    Off-Vocal 对齐抠人声: {ov_info.get('method')} | 时差={ov_info.get('lag_ms')}ms | "
                    f"相关度={ov_info.get('corr')} | 伴奏抵消={ov_info.get('cancel_p80_db')} dB\n"
                    if ov_info
                    else ""
                )
                logs.append(
                    f"  - DIVA-AI 成谱完成 ({summary.get('total_time_s', 0)}s)! "
                    f"BPM={summary.get('detected_bpm')} (一致度={summary.get('phase_coherence')}) | "
                    f"拍点={summary.get('locked_beat_events')} -> 导出音符={summary.get('exported_dsc_targets')}\n"
                    f"{ov_line}"
                    f"    结构: 双押={summary.get('double_chords')} | 三押={summary.get('triple_chords')} | 四押={summary.get('quad_chords')} "
                    f"(多押占比 {summary.get('chord_ratio_pct')}%) | 长条={summary.get('holds')} | 滑键={summary.get('slides')} | 链滑={summary.get('chain_slides')}\n"
                    f"    DSC: {dsc_path}"
                )

                ext_dsc_for_state: Path | None = dsc_path if diff_key != "ex_extreme" else None
                exex_dsc_for_state: Path | None = dsc_path if diff_key == "ex_extreme" else None
                if diff_key == "ex_extreme" and bool(diva_auto_dual_diff):
                    logs.append("  - [一键双难度] 正在复用一阶段拍点缓存 (~15s) 顺手补出普通 Extreme（无滑键）谱面，打包为标准双难度结构...")
                    ext_dsc_path, _, _, ext_summary = run_diva_sega_pipeline(
                        audio_path,
                        out_dir=diva_out_dir,
                        rhythm_ckpt=rhythm_ckpt,
                        layout_ckpt=DIVA_LAYOUT_CKPT,
                        diff="extreme",
                        slide_mode="off",
                        ensemble=ens_n,
                        min_votes=min_v,
                        inst_min_votes=inst_v,
                        chord_bias=float(diva_chord_bias),
                        slide_bias=float(diva_slide_bias),
                        reuse_stage1=True,
                        seed=int(diva_seed),
                        manual_bpm=manual_bpm,
                        manual_offset=manual_offset,
                        flying_time_ms=int(flying_time_ms),
                        stem_mode=stem_mode_key,
                        custom_vocal_path=custom_voc_p,
                        custom_inst_path=custom_inst_p,
                    )
                    ext_dsc_for_state = ext_dsc_path
                    if str(ext_dsc_path) not in chart_downloads:
                        chart_downloads.insert(0, str(ext_dsc_path))
                    logs.append(
                        f"  - [一键双难度] 普通 Extreme 补出完成 ({ext_summary.get('stage2_time_s', ext_summary.get('total_time_s', 0))}s)! "
                        f"音符={ext_summary.get('exported_dsc_targets')} | 双押={ext_summary.get('double_chords')} | 长条={ext_summary.get('holds')}\n"
                        f"    Extreme DSC: {ext_dsc_path}"
                    )

                latest_artifact_state = {
                    "song_name": audio_path.stem,
                    "bpm": int(round(float(summary.get("detected_bpm", 0) or 0))),
                    "source_path": str(audio_path.resolve()),
                    "is_video": audio_path.suffix.lower() in VIDEO_EXTS,
                    "diff": "dual" if (ext_dsc_for_state and exex_dsc_for_state) else diff_key,
                    "dsc_path": str(dsc_path.resolve()),
                    "extreme_dsc_path": str(ext_dsc_for_state.resolve()) if ext_dsc_for_state else "",
                    "ex_extreme_dsc_path": str(exex_dsc_for_state.resolve()) if exex_dsc_for_state else "",
                    "vocals_path": latest_vocals_path or "",
                }
            elif audio_mode == MODE_MAPPERATORINATOR:
                if audio_path.suffix.lower() in VIDEO_EXTS and diva_mod_builder.probe_media_has_audio(audio_path) is False:
                    gr.Warning(f"{audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                    logs.append(f"\n[提示/跳过] {audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                    continue
                gm_id = MAPPER_MODE_CHOICES.get(mapper_gamemode_label, 1)
                v32_out_dir = out_root / "mapperatorinator_v32" / short_stem
                logs.append(
                    f"\n[Mapperatorinator V32] 开始处理: {audio_path.name} "
                    f"(gamemode={gm_id}, diff={mapper_difficulty}, super_timing={mapper_super_timing}, auto_align={mapper_auto_align})"
                )
                osu_path, dsc_path, preview_path, json_path, summary = (
                    mapperatorinator_to_diva.generate_diva_with_mapperatorinator(
                        audio_path,
                        out_dir=v32_out_dir,
                        stem_name=short_stem,
                        gamemode=gm_id,
                        difficulty=float(mapper_difficulty),
                        year=int(mapper_year),
                        super_timing=bool(mapper_super_timing),
                        seed=int(mapper_seed),
                        manual_bpm=manual_bpm,
                        manual_offset=manual_offset,
                        bpm_range=bpm_range,
                        subdivision=int(subdivision),
                        auto_align=bool(mapper_auto_align),
                        prune_ghosts=False,
                        alternate_streams=True,
                        quantize=False,
                        min_hold_ms=int(min_hold),
                        flying_time_ms=int(flying_time_ms),
                        center_only=bool(center_only),
                        export_json=bool(export_json),
                    )
                )
                chart_downloads.extend([str(dsc_path), str(preview_path), str(osu_path)])
                if json_path is not None:
                    chart_downloads.append(str(json_path))
                logs.append(
                    f"  - V32 ({summary['mode']}) 生成完成! 锁定BPM={summary['bpm']} | "
                    f"自动偏移补偿={summary['global_shift_ms']:+.1f}ms | BAR_TIME_SET({int(round(summary['bpm']))}, 3) | "
                    f"总音符={summary['exported_notes']}\n"
                    f"    DSC: {dsc_path}\n"
                    f"    OSU: {osu_path}"
                )
                if not preview_text:
                    all_lines = preview_path.read_text(encoding="utf-8").splitlines()
                    preview_text = "\n".join(all_lines[:55])
                    if len(all_lines) > 55:
                        preview_text += f"\n... (共 {len(all_lines)} 行，完整内容请下载或打开 timeline_preview.txt)"
            else:
                if audio_path.suffix.lower() in VIDEO_EXTS and diva_mod_builder.probe_media_has_audio(audio_path) is False:
                    gr.Warning(f"{audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                    logs.append(f"\n[提示/跳过] {audio_path.name}：{diva_mod_builder.SILENT_VIDEO_MSG}")
                    continue
                sep_dir = out_root / "separated"
                sep_dir.mkdir(parents=True, exist_ok=True)
                logs.append(
                    f"\n[人声+伴奏分离] 开始处理: {audio_path.name} "
                    f"(模型={sep_model}, gate={gate_threshold:.2f}, clean={enable_clean})"
                )
                raw_wav, clean_wav, inst_wav = extract_vocals.extract_vocals(
                    audio_path,
                    out_dir=sep_dir,
                    model=sep_model,
                    gate_threshold=float(gate_threshold),
                    skip_clean=not bool(enable_clean),
                )
                clean_str = str(clean_wav.resolve())
                raw_str = str(raw_wav.resolve())
                inst_str = str(inst_wav.resolve())
                latest_vocals_path = clean_str
                latest_ref_audio = inst_wav.resolve()
                vocals_paths.append(clean_str)
                audio_downloads.extend([clean_str, inst_str])
                if raw_str != clean_str:
                    audio_downloads.append(raw_str)
                logs.append(f"[原始人声] {raw_str}")
                if raw_str != clean_str:
                    logs.append(f"[清洗人声] {clean_str}")
                logs.append(f"[伴奏轨]   {inst_str}")

                if audio_mode == MODE_SOME_MIDI:
                    midi_out_dir = out_root / "diva_some" / short_stem
                    logs.append(
                        f"[SOME 歌声转MIDI] 启动 SOME 推理与 1/16 拍线锁定 "
                        f"(间奏补齐={include_interludes}, 音高排布={melodic_layout}, 吸附={midi_quantize})..."
                    )
                    dsc_path, preview_path, json_path, summary = vocal_to_diva.generate_diva_from_stems(
                        raw_wav,
                        inst_wav,
                        out_dir=midi_out_dir,
                        stem_name=short_stem,
                        engine="some",
                        manual_bpm=manual_bpm,
                        global_shift_ms=manual_offset or 0.0,
                        bpm_range=bpm_range,
                        subdivision=int(subdivision),
                        quantize=bool(midi_quantize),
                        alternate_streams=bool(midi_alternate),
                        min_hold_ms=int(midi_min_hold),
                        flying_time_ms=int(flying_time_ms),
                        min_vocal_note_ms=int(min_vocal_note_ms),
                        interlude_delta=float(interlude_delta),
                        include_interludes=bool(include_interludes),
                        melodic_layout=bool(melodic_layout),
                        export_json=bool(export_json),
                    )
                    chart_downloads.extend([str(dsc_path), str(preview_path)])
                    if json_path is not None:
                        chart_downloads.append(str(json_path))
                    st = summary["stats"]
                    logs.append(
                        f"  - SOME 直出完成! 锁定BPM={summary['bpm']:.1f} | "
                        f"输出音符={summary['exported_notes']} (人声={st['vocal_notes']}, 间奏={st['inst_notes']}, 长条={st['holds_kept']})\n"
                        f"    DSC: {dsc_path}"
                    )
                    if not preview_text:
                        all_lines = preview_path.read_text(encoding="utf-8").splitlines()
                        preview_text = "\n".join(all_lines[:55])
                        if len(all_lines) > 55:
                            preview_text += f"\n... (共 {len(all_lines)} 行，完整内容请下载或打开 timeline_preview.txt)"

    # 2. Direct .osu / .osz conversion
    if chart_files:
        chart_out_root = out_root / "charts"
        chart_out_root.mkdir(parents=True, exist_ok=True)
        opt_params = {
            "no_chords": bool(no_chords),
            "chord_window": int(chord_window),
            "subdivision": int(subdivision),
            "alternate_streams": bool(alternate_streams),
            "quantize": bool(quantize),
            "min_hold": int(min_hold),
        }

        for chart_path in chart_files:
            short_stem = chart_path.stem[:36].strip() or "chart"
            sub_out = chart_out_root / short_stem
            sub_out.mkdir(parents=True, exist_ok=True)
            osu_paths = osu_to_diva.resolve_osu_inputs(
                chart_path,
                sub_out,
                diff_filter.strip() or None,
                bool(convert_all_diffs),
            )
            logs.append(f"\n[谱面转换] {chart_path.name} -> 匹配 {len(osu_paths)} 个难度")

            for osu_path in osu_paths:
                beatmap = osu_to_diva.parse_osu_file(osu_path)
                beat_audio = latest_ref_audio or osu_to_diva.discover_beat_audio(osu_path, sub_out, chart_path)
                ref_onsets_ms = (
                    osu_to_diva.collect_reference_onsets_ms(beat_audio)
                    if beat_audio is not None and beat_audio.is_file()
                    else None
                )
                if manual_offset is not None:
                    global_shift = manual_offset
                elif osu_auto_align and ref_onsets_ms is not None and len(ref_onsets_ms) > 0:
                    global_shift = float(osu_to_diva.estimate_auto_align_shift_ms(beatmap.notes, ref_onsets_ms))
                else:
                    global_shift = 0.0

                beatmap, tempo_analysis = osu_to_diva.resolve_tempo_and_offset(
                    beatmap,
                    audio_path=beat_audio,
                    manual_bpm=manual_bpm,
                    global_shift_ms=global_shift,
                    bpm_range=bpm_range,
                    ref_onsets_ms=ref_onsets_ms,
                    prefer_osu_bpm=(beatmap.mode in (0, 1)),
                )
                diva_notes, eff_flying, stats = osu_to_diva.convert_notes(
                    beatmap,
                    no_chords=bool(no_chords),
                    chord_window_ms=int(chord_window),
                    subdivision=int(subdivision),
                    min_gap_ms=float(min_gap) if int(min_gap) > 0 else None,
                    stream_threshold_ms=float(stream_threshold) if int(stream_threshold) > 0 else None,
                    alternate_streams=bool(alternate_streams),
                    quantize=bool(quantize),
                    quantize_tol_ms=osu_to_diva.DEFAULT_QUANTIZE_TOL_MS,
                    global_shift_ms=global_shift,
                    min_hold_ms=int(min_hold),
                    flying_time_ms=int(flying_time_ms),
                    center_only=bool(center_only),
                    pos_x=osu_to_diva.DEFAULT_CENTER_X,
                    pos_y=osu_to_diva.DEFAULT_CENTER_Y,
                    angle=osu_to_diva.DEFAULT_ANGLE,
                    distance=osu_to_diva.DEFAULT_DISTANCE,
                    amplitude=osu_to_diva.DEFAULT_AMPLITUDE,
                    frequency=osu_to_diva.DEFAULT_FREQUENCY,
                    ref_onsets_ms=ref_onsets_ms,
                    prune_ghosts=bool(osu_prune_ghosts),
                )

                dsc_path = sub_out / f"{osu_path.stem}.dsc"
                preview_name = (
                    "timeline_preview.txt"
                    if len(osu_paths) == 1
                    else f"{osu_path.stem}_timeline_preview.txt"
                )
                preview_path = sub_out / preview_name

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

                chart_downloads.extend([str(dsc_path), str(preview_path)])
                if export_json:
                    json_path = sub_out / f"{osu_path.stem}.json"
                    osu_to_diva.write_json_summary(diva_notes, beatmap, eff_flying, json_path)
                    chart_downloads.append(str(json_path))

                logs.append(
                    f"  - {osu_path.name} (mode={beatmap.mode})\n"
                    f"    节拍: 锁定BPM={tempo_analysis.final_bpm} | 全局偏移={tempo_analysis.global_shift_ms:+.1f}ms\n"
                    f"    输出音符={len(diva_notes)} (过滤多押={stats['dropped_chord_notes']}, 空拍={stats.get('dropped_ghost_notes', 0)}, 连打={stats['stream_merged_notes']})\n"
                    f"    DSC: {dsc_path}"
                )

                if not preview_text:
                    all_lines = preview_path.read_text(encoding="utf-8").splitlines()
                    preview_text = "\n".join(all_lines[:55])
                    if len(all_lines) > 55:
                        preview_text += f"\n... (共 {len(all_lines)} 行，完整内容请下载或打开 timeline_preview.txt)"

    download_files = chart_downloads + audio_downloads
    return (
        "\n".join(logs),
        latest_vocals_path,
        "\n".join(vocals_paths),
        download_files,
        preview_text,
        latest_artifact_state,
    )


def scan_mods_pv_id_ui(mods_dir_str: str, pack_mode_label: str, pack_folder_name: str) -> str:
    mods_dir = Path(mods_dir_str.strip() or str(diva_mod_builder.DEFAULT_MODS_DIR))
    extra_db = None
    if MOD_PACK_MODES.get(pack_mode_label) == "append_pack" and pack_folder_name.strip():
        extra_db = mods_dir / diva_mod_builder._sanitize_folder_name(pack_folder_name) / "rom" / "mod_pv_db.txt"
    free_id, occupied = diva_mod_builder.allocate_free_pv_id(mods_dir, extra_db_path=extra_db, preferred_start=11001)
    if not mods_dir.is_dir():
        return f"未找到目录 {mods_dir}（将使用默认起始 ID: pv_{free_id}）"
    return f"扫描完成：共扫描 {mods_dir.name} 下全部 Mod，已占用 {len(occupied)} 个 PV ID，推荐下一个 100% 无冲突 ID：pv_{free_id}"


def load_latest_to_mod_tab(state: dict | None):
    if not state or not state.get("dsc_path"):
        return (
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            gr.update(),
            "当前还没有刚生成的 AI 谱面，请先在「AI 自动制谱」跑一首歌，或直接拖入本地文件。",
        )
    src = str(state.get("source_path", ""))
    is_vid = bool(state.get("is_video", False))
    dsc = str(state.get("dsc_path", ""))
    diff = str(state.get("diff", "extreme"))
    ext_dsc = str(state.get("extreme_dsc_path", "")) or (dsc if diff != "ex_extreme" else "")
    exex_dsc = str(state.get("ex_extreme_dsc_path", "")) or (dsc if diff == "ex_extreme" else "")
    title = str(state.get("song_name", ""))
    bpm_val = str(state.get("bpm", "")) if state.get("bpm") else ""
    diff_desc = "Extreme + EX-Extreme 标准双难度" if (ext_dsc and exex_dsc) else diff
    return (
        src if is_vid else "",
        "" if is_vid else src,
        ext_dsc,
        exex_dsc,
        title,
        bpm_val,
        f"已自动载入刚生成的素材：{title} ({diff_desc})，如还有 MV 视频或修好的 .dsc 可直接拖入覆盖。",
    )


def _read_text_auto_encoding(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "shift_jis", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _has_lyric_timestamps(text: str) -> bool:
    import re
    if not text:
        return False
    if re.search(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]", text):
        return True
    if re.search(r"\d{1,2}:\d{2}:\d{2}[,.]\d{1,3}\s*-->", text):
        return True
    return False


def _run_align_lyrics_subprocess(
    audio_path: Path,
    raw_lyrics: str,
    *,
    vocal_path: Path | None = None,
    lang_label: str = "自动识别（推荐）",
    model_label: str = "small（极速 ~5秒，推荐）",
    offset_ms: float = 0.0,
) -> tuple[str, Path, str]:
    """Invoke diva_v32/align_lyrics.py in mapperatorinator env and return (lrc_text, lrc_path, stdout)."""
    if not MAPPERATORINATOR_PYTHON.is_file():
        raise FileNotFoundError(f"未找到 mapperatorinator 环境 Python: {MAPPERATORINATOR_PYTHON}")
    script = ROOT_DIR / "diva_v32" / "align_lyrics.py"
    lyrics_dir = DEFAULT_OUT_DIR / "lyrics"
    lyrics_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(ch if (ch.isalnum() or ch in ("_", "-", " ")) else "_" for ch in audio_path.stem)[:40].strip() or "song"
    in_txt = lyrics_dir / f"{safe_stem}_plain.txt"
    out_lrc = lyrics_dir / f"{safe_stem}_aligned.lrc"
    in_txt.write_text(raw_lyrics, encoding="utf-8")

    lang_key = LYRIC_ALIGN_LANGS.get(lang_label, "auto")
    model_key = LYRIC_ALIGN_MODELS.get(model_label, "small")

    cmd = [
        str(MAPPERATORINATOR_PYTHON),
        "-u",
        str(script),
        str(audio_path),
        "--lyrics-file", str(in_txt),
        "--out-lrc", str(out_lrc),
        "--language", lang_key,
        "--model", model_key,
        "--offset-ms", f"{float(offset_ms):.1f}",
    ]
    if vocal_path is not None and vocal_path.is_file():
        cmd.extend(["--vocal-path", str(vocal_path)])

    env = os.environ.copy()
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    res = subprocess.run(cmd, cwd=str(ROOT_DIR), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
    if res.returncode != 0 or not out_lrc.is_file():
        raise RuntimeError(f"AI 歌词打轴失败 (exit={res.returncode}):\n{res.stdout[-1200:]}")
    return out_lrc.read_text(encoding="utf-8"), out_lrc, res.stdout


def _find_cached_vocal_for_source(source_path: Path, state: dict | None) -> Path | None:
    if isinstance(state, dict):
        vp = state.get("vocals_path") or ""
        sp = state.get("source_path") or ""
        if vp and Path(vp).is_file():
            if not sp or Path(sp).name == source_path.name:
                return Path(vp)
    short_stem = source_path.stem[:36].strip()
    if short_stem:
        cand_dir = DEFAULT_OUT_DIR / "diva_ai_sega" / short_stem
        if cand_dir.is_dir():
            for pat in ("*_vocals_offvocal_16k.ogg", "*_vocals_16k.ogg"):
                hits = list(cand_dir.glob(pat))
                if hits:
                    return hits[0]
    return None


def align_lyrics_ui(
    video_file,
    audio_file,
    video_path_txt: str,
    audio_path_txt: str,
    lyrics_file,
    lyrics_text: str,
    lyrics_offset_str: str,
    align_lang_label: str,
    align_model_label: str,
    latest_state: dict | None,
):
    def _pick(file_obj, path_txt: str = "") -> Path | None:
        if file_obj is not None and getattr(file_obj, "name", None):
            p = Path(file_obj.name)
            if p.is_file():
                return p
        s = (path_txt or "").strip().strip('"')
        if s:
            p = Path(s)
            if p.is_file():
                return p
        return None

    a_src = _pick(audio_file, audio_path_txt) or _pick(video_file, video_path_txt)
    if a_src is None:
        return lyrics_text or "", "请先在上方拖入 MV 视频或音频文件（或点「载入刚才 AI 生成的最新谱面与素材」），再执行 AI 自动打轴。"
    if a_src.suffix.lower() in VIDEO_EXTS and diva_mod_builder.probe_media_has_audio(a_src) is False:
        gr.Warning(diva_mod_builder.SILENT_VIDEO_MSG)
        return lyrics_text or "", f"无法自动打轴：{diva_mod_builder.SILENT_VIDEO_MSG}"

    lyr_p = _pick(lyrics_file)
    raw_lyr = _read_text_auto_encoding(lyr_p) if lyr_p is not None else (lyrics_text or "")
    if not raw_lyr.strip():
        return lyrics_text or "", "请先上传纯文本 .txt 歌词文件，或在歌词框中粘贴纯文本歌词后再点击 AI 自动打轴。"

    off_ms = float(lyrics_offset_str.strip()) if (lyrics_offset_str and lyrics_offset_str.strip()) else 0.0
    cached_voc = _find_cached_vocal_for_source(a_src, latest_state)
    try:
        lrc_txt, lrc_path, out_log = _run_align_lyrics_subprocess(
            a_src,
            raw_lyr,
            vocal_path=cached_voc,
            lang_label=align_lang_label,
            model_label=align_model_label,
            offset_ms=off_ms,
        )
        n_lines = sum(1 for ln in lrc_txt.splitlines() if ln.strip() and not ln.strip().endswith("]"))
        voc_note = f"（已直接复用缓存纯人声：{cached_voc.name}）" if cached_voc else "（已自动通过 BS-Roformer 提取人声并缓存）"
        msg = (
            f"=== AI 歌词自动打轴完成！共对齐 {n_lines} 句歌词 ===\n"
            f"音频来源 : {a_src.name} {voc_note}\n"
            f"LRC 保存 : {lrc_path}\n"
            f"提示：带时间戳的 LRC 已自动填入左侧歌词文本框，可直接预览/微调后点「一键合成 Mod」（打包时会自动优先使用已打轴的 LRC）。"
        )
        return lrc_txt, msg
    except Exception as exc:
        return lyrics_text or "", f"AI 歌词打轴失败：{exc}"


def run_mod_packager_ui(
    video_file,
    audio_file,
    cover_file,
    ext_dsc_file,
    exex_dsc_file,
    lyrics_file,
    lyrics_text: str,
    lyrics_offset_str: str,
    auto_align_plain: bool,
    align_lang_label: str,
    align_model_label: str,
    latest_state: dict | None,
    video_path_txt: str,
    audio_path_txt: str,
    ext_dsc_txt: str,
    exex_dsc_txt: str,
    song_name: str,
    song_name_en: str,
    author: str,
    bpm_str: str,
    ext_level: str,
    exex_level: str,
    pack_mode_label: str,
    pack_folder_name: str,
    mods_dir_str: str,
    export_to_game_mods: bool,
    manual_pv_id_str: str,
    generate_cover: bool,
    cover_time_str: str,
    video_res_label: str,
    video_bitrate_label: str,
    video_crf: int,
):
    def _pick(file_obj, path_txt: str = "") -> Path | None:
        if file_obj is not None and getattr(file_obj, "name", None):
            p = Path(file_obj.name)
            if p.is_file():
                return p
        s = (path_txt or "").strip().strip('"')
        if s:
            p = Path(s)
            if p.is_file():
                return p
        return None

    v_path = _pick(video_file, video_path_txt)
    a_path = _pick(audio_file, audio_path_txt)
    cov_path = _pick(cover_file)
    ext_p = _pick(ext_dsc_file, ext_dsc_txt)
    exex_p = _pick(exex_dsc_file, exex_dsc_txt)
    lyr_path = _pick(lyrics_file)

    if ext_p is None and exex_p is None:
        return "请先拖入（或载入）至少一个 .dsc 谱面文件（Extreme 或 EX-Extreme）。", "", None
    if v_path is None and a_path is None:
        return "请先拖入（或载入）MV 视频文件或音乐文件。", "", None
    if v_path is not None and a_path is None and diva_mod_builder.probe_media_has_audio(v_path) is False:
        gr.Warning(diva_mod_builder.SILENT_VIDEO_MSG)
        return f"无法打包 Mod：{diva_mod_builder.SILENT_VIDEO_MSG}", "", None

    lyr_offset = float(lyrics_offset_str.strip()) if (lyrics_offset_str and lyrics_offset_str.strip()) else 0.0
    pasted_lyr = lyrics_text or ""
    file_lyr = _read_text_auto_encoding(lyr_path) if lyr_path is not None else ""
    # Prefer already-timestamped pasted LRC (e.g. from AI Align button) over a plain-text uploaded file
    if _has_lyric_timestamps(pasted_lyr):
        eff_lyrics = pasted_lyr
    elif file_lyr.strip():
        eff_lyrics = file_lyr
    else:
        eff_lyrics = pasted_lyr

    auto_aligned_lrc_path: Path | None = None
    if eff_lyrics.strip() and not _has_lyric_timestamps(eff_lyrics):
        if auto_align_plain:
            a_src = a_path or v_path
            if a_src is not None:
                cached_voc = _find_cached_vocal_for_source(a_src, latest_state)
                eff_lyrics, auto_aligned_lrc_path, _ = _run_align_lyrics_subprocess(
                    a_src,
                    eff_lyrics,
                    vocal_path=cached_voc,
                    lang_label=align_lang_label,
                    model_label=align_model_label,
                    offset_ms=0.0,
                )
        else:
            eff_lyrics = ""

    eff_title = (song_name or "").strip()
    if not eff_title:
        ref = v_path or a_path or ext_p or exex_p
        eff_title = ref.stem if ref else "DIVA_AI_Song"

    scan_dir = Path(mods_dir_str.strip() or str(diva_mod_builder.DEFAULT_MODS_DIR))
    target_dir = scan_dir if export_to_game_mods else (DEFAULT_OUT_DIR / "mods_out")
    target_dir.mkdir(parents=True, exist_ok=True)

    bpm_val = int(round(float(bpm_str.strip()))) if (bpm_str and bpm_str.strip()) else 0
    manual_id = int(manual_pv_id_str.strip()) if (manual_pv_id_str and manual_pv_id_str.strip().isdigit()) else None
    cov_time = float(cover_time_str.strip()) if (cover_time_str and cover_time_str.strip()) else -1.0
    max_h = 720 if "720" in str(video_res_label) else 1080
    maxrate_mbps = MOD_VIDEO_BITRATES.get(video_bitrate_label, 10)
    pack_mode = MOD_PACK_MODES.get(pack_mode_label, "standalone")

    try:
        res = diva_mod_builder.build_megamix_mod(
            song_name=eff_title,
            song_name_en=(song_name_en or "").strip() or eff_title,
            author=(author or "").strip() or "DIVA-AI",
            bpm=bpm_val,
            extreme_dsc=ext_p,
            ex_extreme_dsc=exex_p,
            extreme_level=ext_level,
            ex_extreme_level=exex_level,
            audio_path=a_path,
            video_path=v_path,
            cover_image_path=cov_path,
            cover_time_s=cov_time,
            generate_cover=bool(generate_cover),
            lyrics_text=eff_lyrics,
            lyrics_offset_ms=lyr_offset,
            pack_mode=pack_mode,
            pack_folder_name=(pack_folder_name or "DIVA_AI_SongPack").strip(),
            target_mods_dir=target_dir,
            scan_mods_dir=scan_dir if scan_dir.is_dir() else None,
            manual_pv_id=manual_id,
            video_max_height=max_h,
            video_crf=int(video_crf),
            video_maxrate_mbps=maxrate_mbps,
        )
    except Exception as exc:
        import traceback
        stamp = __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        err_tb = traceback.format_exc()
        hist_log = DEFAULT_OUT_DIR / "mod_history.log"
        hist_log.parent.mkdir(parents=True, exist_ok=True)
        with hist_log.open("a", encoding="utf-8") as hf:
            hf.write(f"[{stamp}] ERROR | {eff_title} | {exc}\n{err_tb}\n")
        return f"打包 Mod 失败：{exc}\n\n详细报错已写入 {hist_log}", "", None

    auto_ext_note = ""
    if res.get("auto_extreme_source"):
        src_tag = str(res["auto_extreme_source"])
        if src_tag.startswith("sibling:"):
            auto_ext_note = f"（已自动配对同目录普通 Extreme：{src_tag[8:]}，写入标准双难度 index 0 + index 1）"
        else:
            auto_ext_note = "（已自动补齐 index 0 Extreme + index 1 EX-Extreme 标准双难度结构，避免单 EX 缺项）"
    lines = [
        f"=== Mega Mix+ Mod 合成完成（总耗时 {res['total_time_s']}s：OGG {res['ogg_time_s']}s / USM {res['usm_time_s']}s / 封面 {res['cover_time_s']}s）===",
        f"分配 PV ID : {res['pv_tag']}（已自动避开现有 {res['occupied_scanned']} 个已占用 ID）",
        f"Mod 目录   : {res['mod_folder']}",
        f"打包模式   : {'追加合集 Mod' if res['pack_mode'] == 'append_pack' else '独立单曲 Mod'}",
        f"曲目参数   : BPM={res['bpm']} | 时长={res['duration_s']}s",
        f"音频 (OGG) : {res['song_ogg']}",
        f"视频 (USM) : {res['movie_usm'] or '未提供视频（仅音频）'}" + (f" ({res['usm_size_mb']} MB, 上限={'不封顶' if maxrate_mbps == 0 else f'{maxrate_mbps}M'})" if res["movie_usm"] else ""),
        f"封面 (2D)  : {res['pvtmb_farc'] or '未生成'} (选歌列表缩略图 + 曲绘背景已写入 mod_spr_db.bin)",
        f"歌词字幕   : {'已注入 ' + str(res['lyric_lines']) + ' 句游玩字幕（写入 mod_pv_db + DSC 0x18' + (f'；自动打轴已存 {auto_aligned_lrc_path.name}' if auto_aligned_lrc_path else '') + '）' if res.get('lyric_lines') else '未提供歌词'}",
        f"谱面 (DSC) : {', '.join(res['dsc_files'])} {auto_ext_note}".rstrip(),
        f"数据库     : {res['mod_pv_db']}",
        f"配置       : {res['config_toml']}",
        "",
        "提示：已自动生成原生 Mega Mix+ 封面/缩略图（兼容 MegaMixThumbnailManager），并自动注入 MOVIE_PLAY/DISP 与 PV_END。",
    ]
    report_txt = "\n".join(lines)

    # Persist per-mod log & global mod_history.log
    stamp = __import__("datetime").datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    mod_log = Path(res["mod_folder"]) / ".diva_ai_cache" / "mod_build.log"
    mod_log.parent.mkdir(parents=True, exist_ok=True)
    with mod_log.open("a", encoding="utf-8") as mf:
        mf.write(f"\n===== [{stamp}] {eff_title} ({res['pv_tag']}) =====\n{report_txt}\n")
    hist_log = DEFAULT_OUT_DIR / "mod_history.log"
    hist_log.parent.mkdir(parents=True, exist_ok=True)
    with hist_log.open("a", encoding="utf-8") as hf:
        hf.write(
            f"[{stamp}] {res['pv_tag']} | {eff_title} | total={res['total_time_s']}s "
            f"(ogg={res['ogg_time_s']}s usm={res['usm_time_s']}s cov={res['cover_time_s']}s) | "
            f"usm={res['usm_size_mb']}MB | dir={res['mod_folder']}\n"
        )

    cov_prev = res["cover_preview"] if res.get("cover_preview") and Path(res["cover_preview"]).is_file() else None
    return report_txt, res["mod_folder"], cov_prev


DIVA_CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

:root, .dark {
    --diva-bg: #090e1a;
    --diva-panel: rgba(15, 23, 42, 0.82);
    --diva-panel-2: rgba(20, 30, 52, 0.72);
    --diva-border: rgba(57, 197, 187, 0.22);
    --diva-teal: #39c5bb;
    --diva-cyan: #38bdf8;
    --diva-pink: #f43f5e;
    --diva-purple: #e879f9;
    --diva-text: #e2e8f0;
    --diva-muted: #94a3b8;
}

body, .gradio-container {
    background:
        radial-gradient(900px 420px at 8% -5%, rgba(57, 197, 187, 0.16), transparent 60%),
        radial-gradient(760px 380px at 94% 0%, rgba(232, 121, 249, 0.13), transparent 58%),
        radial-gradient(640px 360px at 50% 100%, rgba(56, 189, 248, 0.10), transparent 65%),
        #090e1a !important;
    color: var(--diva-text) !important;
    font-family: 'Inter', 'Microsoft YaHei UI', 'PingFang SC', sans-serif !important;
}

.gradio-container {
    max-width: 1320px !important;
    margin: 0 auto !important;
    padding: 18px 22px 32px !important;
}

/* Hero Banner */
.diva-hero {
    position: relative;
    overflow: hidden;
    padding: 22px 26px;
    border-radius: 18px;
    background: linear-gradient(135deg, rgba(15, 23, 42, 0.94), rgba(17, 34, 54, 0.90));
    border: 1px solid rgba(57, 197, 187, 0.34);
    box-shadow: 0 12px 36px rgba(0, 0, 0, 0.42), inset 0 1px 0 rgba(255, 255, 255, 0.06);
    margin-bottom: 14px;
}
.diva-hero::after {
    content: "";
    position: absolute;
    top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, #2dd4bf, #39c5bb, #38bdf8, #e879f9, #f43f5e);
}
.diva-hero-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
}
.diva-title {
    margin: 0;
    font-size: 24px;
    font-weight: 700;
    letter-spacing: 0.3px;
    background: linear-gradient(90deg, #f8fafc 0%, #99f6e4 55%, #7dd3fc 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.diva-sub {
    margin: 8px 0 0;
    color: #94a3b8;
    font-size: 13.5px;
    line-height: 1.6;
}
.diva-icons {
    display: flex;
    gap: 8px;
    align-items: center;
}
.diva-btn-dot {
    width: 28px; height: 28px;
    border-radius: 999px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 13px;
    font-weight: 700;
    border: 1px solid rgba(255,255,255,0.16);
    background: rgba(15, 23, 42, 0.75);
}
.dot-tri { color: #2dd4bf; box-shadow: 0 0 12px rgba(45, 212, 191, 0.30); }
.dot-cir { color: #fb7185; box-shadow: 0 0 12px rgba(251, 113, 133, 0.30); }
.dot-cro { color: #38bdf8; box-shadow: 0 0 12px rgba(56, 189, 248, 0.30); }
.dot-squ { color: #e879f9; box-shadow: 0 0 12px rgba(232, 121, 249, 0.30); }
.diva-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 12px;
}
.diva-badge {
    font-size: 11.5px;
    font-weight: 500;
    color: #cbd5e1;
    padding: 3px 10px;
    border-radius: 999px;
    background: rgba(57, 197, 187, 0.10);
    border: 1px solid rgba(57, 197, 187, 0.28);
}

/* Glass Cards & Inputs */
.diva-card {
    background: var(--diva-panel) !important;
    border: 1px solid var(--diva-border) !important;
    border-radius: 16px !important;
    padding: 14px !important;
    box-shadow: 0 8px 26px rgba(0, 0, 0, 0.30) !important;
}
.gradio-container .block,
.gradio-container .form,
.gradio-container .panel {
    background: rgba(15, 23, 42, 0.62) !important;
    border-color: rgba(148, 163, 184, 0.16) !important;
    border-radius: 12px !important;
}
.gradio-container label span,
.gradio-container .label-wrap span {
    color: #cbd5e1 !important;
    font-weight: 500 !important;
    font-size: 13px !important;
}
.gradio-container input[type="text"],
.gradio-container input[type="number"],
.gradio-container textarea,
.gradio-container select {
    background: rgba(9, 14, 26, 0.85) !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 10px !important;
}
.gradio-container input:focus,
.gradio-container textarea:focus {
    border-color: #39c5bb !important;
    box-shadow: 0 0 0 2px rgba(57, 197, 187, 0.22) !important;
}

/* Primary CTA Button */
#diva-run-btn, #diva-mod-btn {
    background: linear-gradient(135deg, #0d9488 0%, #39c5bb 52%, #0284c7 100%) !important;
    color: #04131c !important;
    font-weight: 700 !important;
    font-size: 15.5px !important;
    letter-spacing: 0.4px !important;
    border: none !important;
    border-radius: 12px !important;
    min-height: 48px !important;
    box-shadow: 0 8px 24px rgba(57, 197, 187, 0.34) !important;
    transition: transform 0.14s ease, box-shadow 0.18s ease, filter 0.18s ease !important;
}
#diva-run-btn:hover, #diva-mod-btn:hover {
    transform: translateY(-1px) !important;
    filter: brightness(1.08) !important;
    box-shadow: 0 12px 30px rgba(57, 197, 187, 0.48) !important;
}
#diva-open-btn, #diva-scan-btn, #diva-load-latest-btn, #diva-open-mod-btn {
    background: rgba(30, 41, 59, 0.9) !important;
    color: #99f6e4 !important;
    border: 1px solid rgba(57, 197, 187, 0.35) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
}
#diva-open-btn:hover, #diva-scan-btn:hover, #diva-load-latest-btn:hover, #diva-open-mod-btn:hover {
    background: rgba(57, 197, 187, 0.18) !important;
}

/* Tabs */
.gradio-container .tab-nav {
    border-bottom: 1px solid rgba(57, 197, 187, 0.22) !important;
    gap: 6px !important;
}
.gradio-container .tab-nav button {
    color: #94a3b8 !important;
    font-weight: 600 !important;
    border-radius: 10px 10px 0 0 !important;
    padding: 9px 16px !important;
}
.gradio-container .tab-nav button.selected {
    color: #5eead4 !important;
    background: rgba(57, 197, 187, 0.12) !important;
    border-color: rgba(57, 197, 187, 0.35) !important;
}

/* Monospace Timeline & Log Boxes */
#diva-preview textarea,
#diva-log textarea {
    font-family: 'JetBrains Mono', 'Cascadia Mono', 'Consolas', monospace !important;
    font-size: 12.2px !important;
    line-height: 1.55 !important;
    background: rgba(6, 10, 20, 0.92) !important;
    color: #d1fae5 !important;
}
#diva-log textarea {
    color: #e2e8f0 !important;
}

/* File dropzone */
#diva-dropzone {
    border: 1.5px dashed rgba(57, 197, 187, 0.42) !important;
    background: rgba(10, 18, 34, 0.72) !important;
    border-radius: 14px !important;
}
#diva-dropzone:hover {
    border-color: #39c5bb !important;
    background: rgba(57, 197, 187, 0.06) !important;
}

.diva-author-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    color: #fff1f2 !important;
    text-decoration: none !important;
    background: linear-gradient(135deg, rgba(251, 114, 153, 0.28), rgba(57, 197, 187, 0.24));
    border: 1px solid rgba(251, 114, 153, 0.52);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
.diva-author-pill:hover {
    transform: translateY(-1px);
    box-shadow: 0 4px 14px rgba(251, 114, 153, 0.35);
}
.diva-credit-footer {
    margin-top: 16px;
    padding: 12px 18px;
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(57, 197, 187, 0.20);
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 12.5px;
    color: #94a3b8;
}
.diva-credit-footer a {
    color: #5eead4 !important;
    font-weight: 600;
    text-decoration: none;
}
.diva-credit-footer a:hover {
    text-decoration: underline;
}

#diva-lang-switch {
    max-width: 320px;
    margin-left: auto !important;
    margin-bottom: 6px !important;
    background: rgba(15, 23, 42, 0.78) !important;
    border: 1px solid rgba(57, 197, 187, 0.34) !important;
    border-radius: 12px !important;
    padding: 4px 10px !important;
}
footer {
    opacity: 0.45 !important;
}
"""

DIVA_HERO_HTML = """
<div class="diva-hero">
  <div class="diva-hero-top">
    <div>
      <h1 class="diva-title">Project DIVA Mega Mix+ AI 制谱工作台</h1>
      <p class="diva-sub">
        拖入任意原曲音频即可直出 Comfy Studio 可玩 <b>.dsc</b> 谱面 ——
        一阶段 <b>BS-Roformer 双轨人声自回归采音</b> 锁死拍点，二阶段 <b>SEGA 官方 T0 排键模型</b> 自动生成按键花色、多押、长条与 2D 飞行轨迹。
      </p>
    </div>
    <div class="diva-icons" aria-hidden="true">
      <span class="diva-btn-dot dot-tri">△</span>
      <span class="diva-btn-dot dot-cir">○</span>
      <span class="diva-btn-dot dot-cro">×</span>
      <span class="diva-btn-dot dot-squ">□</span>
    </div>
  </div>
  <div class="diva-badges">
    <a class="diva-author-pill" href="https://space.bilibili.com/431800225" target="_blank" rel="noopener noreferrer">
      ✦ Author: KuRnTa · B站主页
    </a>
    <span class="diva-badge">Stage-1 · 216M 双轨人声采音</span>
    <span class="diva-badge">Stage-2 · 294首 SEGA 官方 T0 排键</span>
    <span class="diva-badge">防漏音 2/7 共识开关</span>
    <span class="diva-badge">一键合成 Mega Mix+ Mod (.usm + .ogg + .dsc)</span>
  </div>
</div>
"""

DIVA_FOOTER_HTML = """
<div class="diva-credit-footer">
  <div>
    Made by <b>KuRnTa</b> ｜ Project DIVA Mega Mix+ AI Auto-Charter &amp; Mod Builder
  </div>
  <div>
    Bilibili 主页：
    <a href="https://space.bilibili.com/431800225" target="_blank" rel="noopener noreferrer">
      space.bilibili.com/431800225
    </a>
    &nbsp;·&nbsp; 免费开源项目，谨防付费倒卖
  </div>
</div>
"""


def build_ui() -> gr.Blocks:
    theme = gr.themes.Soft(
        primary_hue="teal",
        secondary_hue="sky",
        neutral_hue="slate",
    ).set(
        body_background_fill="#090e1a",
        body_text_color="#e2e8f0",
        block_background_fill="#0f172a",
        block_border_color="#1e293b",
        block_label_text_color="#cbd5e1",
        input_background_fill="#0b1220",
        input_border_color="#334155",
    )

    lang0 = i18n.DEFAULT_LANG
    with gr.Blocks(
        title="DIVA AI Auto-Charter & Mod Builder · 双轨采音 + SEGA T0",
        theme=theme,
        css=DIVA_CUSTOM_CSS,
    ) as demo:
        with gr.Row():
            ui_lang = gr.Radio(
                choices=[i18n.LANG_ZH, i18n.LANG_EN],
                value=lang0,
                label="🌐 语言 / Language",
                interactive=True,
                elem_id="diva-lang-switch",
            )
        hero_html = gr.HTML(i18n.HERO_HTML[lang0])
        latest_run_state = gr.State({})

        with gr.Tabs():
            # ==================== TAB 1: AI 自动制谱 / AI Auto-Charter ====================
            with gr.TabItem("AI 自动制谱 / AI Auto-Charter"):
                with gr.Row(equal_height=False):
                    # Left Column: Dropzone, Mode, Output Dir, Primary Action
                    with gr.Column(scale=5, elem_classes=["diva-card"]):
                        drop_files = gr.File(
                            label=i18n.L("drop_files", lang0),
                            file_count="multiple",
                            type="file",
                            elem_id="diva-dropzone",
                        )
                        audio_mode = gr.Radio(
                            choices=i18n.choices_for(i18n.AUDIO_MODE_PAIRS, lang0),
                            value=i18n.choices_for(i18n.AUDIO_MODE_PAIRS, lang0)[0],
                            label=i18n.L("audio_mode", lang0),
                        )
                        detected_box = gr.Textbox(
                            label=i18n.L("detected_box", lang0),
                            value="等待拖入文件（支持多选批量出谱）" if lang0 == i18n.LANG_ZH else "Waiting for audio/MV or .osu/.osz files (multi-file supported)",
                            lines=3,
                            interactive=False,
                        )
                        with gr.Row():
                            out_dir_box = gr.Textbox(
                                label=i18n.L("out_dir_box", lang0),
                                value=str(DEFAULT_OUT_DIR),
                                scale=3,
                            )
                            open_dir_btn = gr.Button(i18n.L("open_dir_btn", lang0), scale=1, elem_id="diva-open-btn")

                        run_btn = gr.Button(i18n.L("run_btn", lang0), variant="primary", elem_id="diva-run-btn")

                    # Right Column: Clean Tabbed Settings (Daily DIVA-AI vs Legacy Toolbox)
                    with gr.Column(scale=7, elem_classes=["diva-card"]):
                        with gr.Tabs():
                            with gr.TabItem("DIVA-AI 专属制谱 / DIVA-AI Charting"):
                                with gr.Row():
                                    diva_rhythm_label = gr.Dropdown(
                                        choices=i18n.choices_for(i18n.DIVA_RHYTHM_PAIRS, lang0),
                                        value=i18n.choices_for(i18n.DIVA_RHYTHM_PAIRS, lang0)[0],
                                        label=i18n.L("diva_rhythm_label", lang0),
                                    )
                                    diva_sensitivity_label = gr.Dropdown(
                                        choices=i18n.choices_for(i18n.DIVA_SENSITIVITY_PAIRS, lang0),
                                        value=i18n.choices_for(i18n.DIVA_SENSITIVITY_PAIRS, lang0)[0],
                                        label=i18n.L("diva_sensitivity_label", lang0),
                                    )
                                diva_slide_label = gr.Dropdown(
                                    choices=i18n.choices_for(i18n.DIVA_SLIDE_PAIRS, lang0),
                                    value=i18n.choices_for(i18n.DIVA_SLIDE_PAIRS, lang0)[0],
                                    label=i18n.L("diva_slide_label", lang0),
                                )
                                with gr.Row():
                                    diva_chord_bias = gr.Slider(
                                        -0.5, 1.5, value=0.70, step=0.05,
                                        label=i18n.L("diva_chord_bias", lang0),
                                    )
                                    diva_slide_bias = gr.Slider(
                                        -1.0, 0.5, value=-0.35, step=0.05,
                                        label=i18n.L("diva_slide_bias", lang0),
                                    )
                                with gr.Row():
                                    diva_reuse_stage1 = gr.Checkbox(
                                        label=i18n.L("diva_reuse_stage1", lang0),
                                        value=False,
                                    )
                                    diva_auto_dual_diff = gr.Checkbox(
                                        label=i18n.L("diva_auto_dual_diff", lang0),
                                        value=True,
                                    )
                                    diva_seed = gr.Number(value=42, precision=0, label=i18n.L("diva_seed", lang0))

                                with gr.Accordion(i18n.L("acc_stem", lang0), open=False) as acc_stem:
                                    diva_stem_mode_label = gr.Dropdown(
                                        choices=i18n.choices_for(i18n.DIVA_STEM_PAIRS, lang0),
                                        value=i18n.choices_for(i18n.DIVA_STEM_PAIRS, lang0)[0],
                                        label=i18n.L("diva_stem_mode_label", lang0),
                                    )
                                    with gr.Row():
                                        diva_custom_vocal_file = gr.File(
                                            label=i18n.L("diva_custom_vocal_file", lang0),
                                            file_count="single",
                                            type="file",
                                        )
                                        diva_custom_inst_file = gr.File(
                                            label=i18n.L("diva_custom_inst_file", lang0),
                                            file_count="single",
                                            type="file",
                                        )

                                with gr.Accordion(i18n.L("acc_tempo", lang0), open=False) as acc_tempo:
                                    with gr.Row():
                                        manual_bpm_box = gr.Textbox(label=i18n.L("manual_bpm_box", lang0), placeholder=i18n.L("manual_bpm_ph", lang0))
                                        global_offset_box = gr.Textbox(label=i18n.L("global_offset_box", lang0), placeholder=i18n.L("global_offset_ph", lang0))
                                    with gr.Row():
                                        flying_time_ms = gr.Slider(
                                            200, 1500, value=1000, step=50,
                                            label=i18n.L("flying_time_ms", lang0),
                                        )
                                        export_json = gr.Checkbox(label=i18n.L("export_json", lang0), value=True)
                                    with gr.Row():
                                        bpm_min_box = gr.Number(value=85, label=i18n.L("bpm_min_box", lang0))
                                        bpm_max_box = gr.Number(value=195, label=i18n.L("bpm_max_box", lang0))
                                        subdivision_box = gr.Dropdown(choices=[4, 2, 8], value=4, label=i18n.L("subdivision_box", lang0))
                                        center_only = gr.Checkbox(label=i18n.L("center_only", lang0), value=False)

                            with gr.TabItem("进阶工具箱 / Legacy Toolbox"):
                                with gr.Accordion(i18n.L("acc_mapper", lang0), open=False) as acc_mapper:
                                    mapper_gamemode_label = gr.Dropdown(
                                        choices=i18n.choices_for(i18n.MAPPER_MODE_PAIRS, lang0),
                                        value=i18n.choices_for(i18n.MAPPER_MODE_PAIRS, lang0)[0],
                                        label=i18n.L("mapper_gamemode_label", lang0),
                                    )
                                    with gr.Row():
                                        mapper_difficulty = gr.Slider(
                                            2.0, 7.0, value=4.2, step=0.1, label=i18n.L("mapper_difficulty", lang0)
                                        )
                                        mapper_year = gr.Slider(2015, 2024, value=2023, step=1, label=i18n.L("mapper_year", lang0))
                                    with gr.Row():
                                        mapper_super_timing = gr.Checkbox(label=i18n.L("mapper_super_timing", lang0), value=True)
                                        mapper_auto_align = gr.Checkbox(label=i18n.L("mapper_auto_align", lang0), value=True)
                                        mapper_seed = gr.Number(value=42, precision=0, label=i18n.L("mapper_seed", lang0))

                                with gr.Accordion(i18n.L("acc_some", lang0), open=False) as acc_some:
                                    sep_model = gr.Dropdown(
                                        choices=[extract_vocals.DEFAULT_MODEL, extract_vocals.ALT_MODEL],
                                        value=extract_vocals.DEFAULT_MODEL,
                                        label=i18n.L("sep_model", lang0),
                                    )
                                    with gr.Row():
                                        gate_threshold = gr.Slider(0.01, 0.12, value=0.04, step=0.01, label=i18n.L("gate_threshold", lang0))
                                        enable_clean = gr.Checkbox(label=i18n.L("enable_clean", lang0), value=True)
                                    with gr.Row():
                                        include_interludes = gr.Checkbox(label=i18n.L("include_interludes", lang0), value=True)
                                        melodic_layout = gr.Checkbox(label=i18n.L("melodic_layout", lang0), value=True)
                                        midi_quantize = gr.Checkbox(label=i18n.L("midi_quantize", lang0), value=True)
                                        midi_alternate = gr.Checkbox(label=i18n.L("midi_alternate", lang0), value=True)
                                    with gr.Row():
                                        min_vocal_note_ms = gr.Slider(30, 120, value=55, step=5, label=i18n.L("min_vocal_note_ms", lang0))
                                        interlude_delta = gr.Slider(0.04, 0.25, value=0.08, step=0.02, label=i18n.L("interlude_delta", lang0))
                                        midi_min_hold = gr.Slider(250, 900, value=450, step=25, label=i18n.L("midi_min_hold", lang0))

                                with gr.Accordion(i18n.L("acc_osu", lang0), open=False) as acc_osu:
                                    with gr.Row():
                                        diff_filter = gr.Textbox(label=i18n.L("diff_filter", lang0), placeholder=i18n.L("diff_filter_ph", lang0))
                                        convert_all_diffs = gr.Checkbox(label=i18n.L("convert_all_diffs", lang0), value=False)
                                    with gr.Row():
                                        osu_auto_align = gr.Checkbox(label=i18n.L("osu_auto_align", lang0), value=True)
                                        osu_prune_ghosts = gr.Checkbox(label=i18n.L("osu_prune_ghosts", lang0), value=False)
                                        no_chords = gr.Checkbox(label=i18n.L("no_chords", lang0), value=True)
                                        alternate_streams = gr.Checkbox(label=i18n.L("alternate_streams", lang0), value=True)
                                        quantize_box = gr.Checkbox(label=i18n.L("quantize_box", lang0), value=False)
                                    with gr.Row():
                                        chord_window = gr.Slider(0, 80, value=25, step=5, label=i18n.L("chord_window", lang0))
                                        min_gap = gr.Slider(0, 200, value=0, step=5, label=i18n.L("min_gap", lang0))
                                        stream_threshold = gr.Slider(0, 400, value=0, step=10, label=i18n.L("stream_threshold", lang0))
                                        min_hold = gr.Slider(100, 600, value=250, step=10, label=i18n.L("min_hold", lang0))

                # Bottom Output Dashboard
                with gr.Group(elem_classes=["diva-card"]):
                    with gr.Tabs():
                        with gr.TabItem("成谱产物与运行日志 / Outputs & Logs"):
                            with gr.Row():
                                with gr.Column(scale=6):
                                    status_log = gr.Textbox(
                                        label=i18n.L("status_log", lang0),
                                        lines=9,
                                        interactive=False,
                                        elem_id="diva-log",
                                    )
                                with gr.Column(scale=4):
                                    output_files = gr.File(
                                        label=i18n.L("output_files", lang0),
                                        interactive=False,
                                    )
                            with gr.Row():
                                vocals_audio = gr.Audio(
                                    label=i18n.L("vocals_audio", lang0),
                                    type="filepath",
                                    interactive=False,
                                )
                                vocals_path_box = gr.Textbox(
                                    label=i18n.L("vocals_path_box", lang0),
                                    lines=2,
                                    interactive=False,
                                )

                        with gr.TabItem("时间轴预览 / Timeline Preview"):
                            preview_box = gr.Textbox(
                                label="timeline_preview.txt",
                                lines=18,
                                interactive=False,
                                elem_id="diva-preview",
                            )

            # ==================== TAB 2: 一键合成 Mega Mix+ Mod ====================
            with gr.TabItem("一键合成 Mod / One-Click Mod Builder"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=5, elem_classes=["diva-card"]):
                        load_latest_btn = gr.Button(
                            i18n.L("load_latest_btn", lang0),
                            elem_id="diva-load-latest-btn",
                        )
                        with gr.Row():
                            mod_video_file = gr.File(
                                label=i18n.L("mod_video_file", lang0),
                                file_count="single",
                                type="file",
                            )
                            mod_audio_file = gr.File(
                                label=i18n.L("mod_audio_file", lang0),
                                file_count="single",
                                type="file",
                            )
                        with gr.Row():
                            mod_ext_dsc_file = gr.File(
                                label=i18n.L("mod_ext_dsc_file", lang0),
                                file_count="single",
                                type="file",
                            )
                            mod_exex_dsc_file = gr.File(
                                label=i18n.L("mod_exex_dsc_file", lang0),
                                file_count="single",
                                type="file",
                            )
                        mod_cover_file = gr.File(
                            label=i18n.L("mod_cover_file", lang0),
                            file_count="single",
                            type="file",
                        )
                        with gr.Accordion(i18n.L("acc_lyrics", lang0), open=False) as acc_lyrics:
                            mod_lyrics_file = gr.File(
                                label=i18n.L("mod_lyrics_file", lang0),
                                file_count="single",
                                type="file",
                            )
                            mod_lyrics_text = gr.Textbox(
                                label=i18n.L("mod_lyrics_text", lang0),
                                placeholder=i18n.L("mod_lyrics_ph", lang0),
                                lines=6,
                            )
                            with gr.Row():
                                mod_align_lang = gr.Dropdown(
                                    choices=i18n.choices_for(i18n.LYRIC_LANG_PAIRS, lang0),
                                    value=i18n.choices_for(i18n.LYRIC_LANG_PAIRS, lang0)[0],
                                    label=i18n.L("mod_align_lang", lang0),
                                )
                                mod_align_model = gr.Dropdown(
                                    choices=i18n.choices_for(i18n.LYRIC_MODEL_PAIRS, lang0),
                                    value=i18n.choices_for(i18n.LYRIC_MODEL_PAIRS, lang0)[0],
                                    label=i18n.L("mod_align_model", lang0),
                                )
                            with gr.Row():
                                mod_align_btn = gr.Button(
                                    i18n.L("mod_align_btn", lang0),
                                    elem_id="diva-scan-btn",
                                )
                                mod_auto_align_plain = gr.Checkbox(
                                    label=i18n.L("mod_auto_align_plain", lang0),
                                    value=True,
                                )
                            mod_lyrics_offset = gr.Textbox(
                                label=i18n.L("mod_lyrics_offset", lang0),
                                placeholder="0",
                            )
                        with gr.Accordion(i18n.L("acc_paths", lang0), open=False) as acc_paths:
                            mod_video_path_txt = gr.Textbox(label=i18n.L("mod_video_path_txt", lang0), placeholder=i18n.L("mod_video_path_ph", lang0))
                            mod_audio_path_txt = gr.Textbox(label=i18n.L("mod_audio_path_txt", lang0), placeholder=i18n.L("mod_audio_path_ph", lang0))
                            mod_ext_dsc_txt = gr.Textbox(label=i18n.L("mod_ext_dsc_txt", lang0))
                            mod_exex_dsc_txt = gr.Textbox(label=i18n.L("mod_exex_dsc_txt", lang0))

                    with gr.Column(scale=7, elem_classes=["diva-card"]):
                        with gr.Row():
                            mod_song_name = gr.Textbox(label=i18n.L("mod_song_name", lang0), placeholder=i18n.L("mod_song_name_ph", lang0))
                            mod_song_name_en = gr.Textbox(label=i18n.L("mod_song_name_en", lang0), placeholder=i18n.L("mod_song_name_en_ph", lang0))
                        with gr.Row():
                            mod_author = gr.Textbox(label=i18n.L("mod_author", lang0), value="DIVA-AI")
                            mod_bpm = gr.Textbox(label=i18n.L("mod_bpm", lang0), placeholder=i18n.L("mod_bpm_ph", lang0))
                            mod_ext_lv = gr.Dropdown(
                                choices=diva_mod_builder.LEVEL_CHOICES,
                                value="PV_LV_08_5",
                                label=i18n.L("mod_ext_lv", lang0),
                            )
                            mod_exex_lv = gr.Dropdown(
                                choices=diva_mod_builder.LEVEL_CHOICES,
                                value="PV_LV_09_0",
                                label=i18n.L("mod_exex_lv", lang0),
                            )

                        mod_pack_mode = gr.Radio(
                            choices=i18n.choices_for(i18n.MOD_PACK_PAIRS, lang0),
                            value=i18n.choices_for(i18n.MOD_PACK_PAIRS, lang0)[0],
                            label=i18n.L("mod_pack_mode", lang0),
                        )
                        with gr.Row():
                            mod_pack_folder = gr.Textbox(
                                label=i18n.L("mod_pack_folder", lang0),
                                value="DIVA_AI_SongPack",
                            )
                            mod_manual_pv_id = gr.Textbox(
                                label=i18n.L("mod_manual_pv_id", lang0),
                                placeholder=i18n.L("mod_manual_pv_id_ph", lang0),
                            )

                        with gr.Row():
                            mod_game_dir = gr.Textbox(
                                label=i18n.L("mod_game_dir", lang0),
                                value=str(diva_mod_builder.DEFAULT_MODS_DIR),
                                scale=3,
                            )
                            scan_id_btn = gr.Button(i18n.L("scan_id_btn", lang0), scale=1, elem_id="diva-scan-btn")

                        with gr.Row():
                            mod_export_direct = gr.Checkbox(
                                label=i18n.L("mod_export_direct", lang0),
                                value=True,
                            )
                            mod_gen_cover = gr.Checkbox(
                                label=i18n.L("mod_gen_cover", lang0),
                                value=True,
                            )
                        with gr.Accordion(i18n.L("acc_video", lang0), open=False) as acc_video:
                            with gr.Row():
                                mod_cover_time = gr.Textbox(
                                    label=i18n.L("mod_cover_time", lang0),
                                    placeholder=i18n.L("mod_cover_time_ph", lang0),
                                )
                                mod_video_res = gr.Dropdown(
                                    choices=i18n.choices_for(i18n.MOD_RES_PAIRS, lang0),
                                    value=i18n.choices_for(i18n.MOD_RES_PAIRS, lang0)[0],
                                    label=i18n.L("mod_video_res", lang0),
                                )
                                mod_video_bitrate = gr.Dropdown(
                                    choices=i18n.choices_for(i18n.MOD_BITRATE_PAIRS, lang0),
                                    value=i18n.choices_for(i18n.MOD_BITRATE_PAIRS, lang0)[0],
                                    label=i18n.L("mod_video_bitrate", lang0),
                                )
                                mod_video_crf = gr.Slider(
                                    20, 34, value=28, step=1,
                                    label=i18n.L("mod_video_crf", lang0),
                                )

                        mod_build_btn = gr.Button(
                            i18n.L("mod_build_btn", lang0),
                            variant="primary",
                            elem_id="diva-mod-btn",
                        )

                with gr.Group(elem_classes=["diva-card"]):
                    with gr.Row():
                        mod_status_log = gr.Textbox(
                            label=i18n.L("mod_status_log", lang0),
                            lines=10,
                            interactive=False,
                            elem_id="diva-log",
                            scale=5,
                        )
                        with gr.Column(scale=3):
                            mod_cover_preview = gr.Image(
                                label=i18n.L("mod_cover_preview", lang0),
                                type="filepath",
                                interactive=False,
                            )
                        with gr.Column(scale=2):
                            mod_out_folder_box = gr.Textbox(label=i18n.L("mod_out_folder_box", lang0), lines=3, interactive=False)
                            open_mod_folder_btn = gr.Button(i18n.L("open_mod_folder_btn", lang0), elem_id="diva-open-mod-btn")

        drop_files.change(inspect_uploaded_files, inputs=[drop_files, audio_mode], outputs=detected_box)
        audio_mode.change(inspect_uploaded_files, inputs=[drop_files, audio_mode], outputs=detected_box)
        open_dir_btn.click(open_folder, inputs=out_dir_box, outputs=status_log)
        run_btn.click(
            run_pipeline,
            inputs=[
                drop_files,
                audio_mode,
                out_dir_box,
                diva_rhythm_label,
                diva_sensitivity_label,
                diva_slide_label,
                diva_chord_bias,
                diva_slide_bias,
                diva_reuse_stage1,
                diva_auto_dual_diff,
                diva_seed,
                diva_stem_mode_label,
                diva_custom_vocal_file,
                diva_custom_inst_file,
                mapper_gamemode_label,
                mapper_difficulty,
                mapper_super_timing,
                mapper_auto_align,
                mapper_year,
                mapper_seed,
                manual_bpm_box,
                global_offset_box,
                bpm_min_box,
                bpm_max_box,
                subdivision_box,
                flying_time_ms,
                center_only,
                export_json,
                sep_model,
                gate_threshold,
                enable_clean,
                include_interludes,
                melodic_layout,
                midi_quantize,
                midi_alternate,
                min_vocal_note_ms,
                interlude_delta,
                midi_min_hold,
                diff_filter,
                convert_all_diffs,
                osu_auto_align,
                osu_prune_ghosts,
                no_chords,
                alternate_streams,
                quantize_box,
                chord_window,
                min_gap,
                stream_threshold,
                min_hold,
            ],
            outputs=[status_log, vocals_audio, vocals_path_box, output_files, preview_box, latest_run_state],
        )

        # Tab 2 Mod Builder events
        scan_id_btn.click(
            scan_mods_pv_id_ui,
            inputs=[mod_game_dir, mod_pack_mode, mod_pack_folder],
            outputs=mod_status_log,
        )
        load_latest_btn.click(
            load_latest_to_mod_tab,
            inputs=[latest_run_state],
            outputs=[
                mod_video_path_txt,
                mod_audio_path_txt,
                mod_ext_dsc_txt,
                mod_exex_dsc_txt,
                mod_song_name,
                mod_bpm,
                mod_status_log,
            ],
        )
        mod_align_btn.click(
            align_lyrics_ui,
            inputs=[
                mod_video_file,
                mod_audio_file,
                mod_video_path_txt,
                mod_audio_path_txt,
                mod_lyrics_file,
                mod_lyrics_text,
                mod_lyrics_offset,
                mod_align_lang,
                mod_align_model,
                latest_run_state,
            ],
            outputs=[mod_lyrics_text, mod_status_log],
        )
        mod_build_btn.click(
            run_mod_packager_ui,
            inputs=[
                mod_video_file,
                mod_audio_file,
                mod_cover_file,
                mod_ext_dsc_file,
                mod_exex_dsc_file,
                mod_lyrics_file,
                mod_lyrics_text,
                mod_lyrics_offset,
                mod_auto_align_plain,
                mod_align_lang,
                mod_align_model,
                latest_run_state,
                mod_video_path_txt,
                mod_audio_path_txt,
                mod_ext_dsc_txt,
                mod_exex_dsc_txt,
                mod_song_name,
                mod_song_name_en,
                mod_author,
                mod_bpm,
                mod_ext_lv,
                mod_exex_lv,
                mod_pack_mode,
                mod_pack_folder,
                mod_game_dir,
                mod_export_direct,
                mod_manual_pv_id,
                mod_gen_cover,
                mod_cover_time,
                mod_video_res,
                mod_video_bitrate,
                mod_video_crf,
            ],
            outputs=[mod_status_log, mod_out_folder_box, mod_cover_preview],
        )
        open_mod_folder_btn.click(open_folder, inputs=mod_out_folder_box, outputs=mod_status_log)
        footer_html = gr.HTML(i18n.FOOTER_HTML[lang0])

        def _switch_ui_language(
            lang,
            cur_audio_mode,
            cur_rhythm,
            cur_sens,
            cur_slide,
            cur_stem,
            cur_mapper_gm,
            cur_align_lang,
            cur_align_model,
            cur_pack_mode,
            cur_vid_res,
            cur_vid_br,
        ):
            def _u(key: str):
                return gr.update(label=i18n.L(key, lang))

            def _tb(key: str, ph_key: str):
                return gr.update(label=i18n.L(key, lang), placeholder=i18n.L(ph_key, lang))

            def _btn(key: str):
                return gr.update(value=i18n.L(key, lang))

            def _dd(key: str, pairs, cur_val):
                return gr.update(
                    label=i18n.L(key, lang),
                    choices=i18n.choices_for(pairs, lang),
                    value=i18n.translate_choice(cur_val, pairs, lang),
                )

            return (
                gr.update(value=i18n.HERO_HTML[lang]),
                gr.update(value=i18n.FOOTER_HTML[lang]),
                _u("drop_files"),
                _dd("audio_mode", i18n.AUDIO_MODE_PAIRS, cur_audio_mode),
                _u("detected_box"),
                _u("out_dir_box"),
                _btn("open_dir_btn"),
                _btn("run_btn"),
                _dd("diva_rhythm_label", i18n.DIVA_RHYTHM_PAIRS, cur_rhythm),
                _dd("diva_sensitivity_label", i18n.DIVA_SENSITIVITY_PAIRS, cur_sens),
                _dd("diva_slide_label", i18n.DIVA_SLIDE_PAIRS, cur_slide),
                _u("diva_chord_bias"),
                _u("diva_slide_bias"),
                _u("diva_reuse_stage1"),
                _u("diva_auto_dual_diff"),
                _u("diva_seed"),
                gr.Accordion.update(label=i18n.L("acc_stem", lang)),
                _dd("diva_stem_mode_label", i18n.DIVA_STEM_PAIRS, cur_stem),
                _u("diva_custom_vocal_file"),
                _u("diva_custom_inst_file"),
                gr.Accordion.update(label=i18n.L("acc_tempo", lang)),
                _tb("manual_bpm_box", "manual_bpm_ph"),
                _tb("global_offset_box", "global_offset_ph"),
                _u("flying_time_ms"),
                _u("export_json"),
                _u("bpm_min_box"),
                _u("bpm_max_box"),
                _u("subdivision_box"),
                _u("center_only"),
                gr.Accordion.update(label=i18n.L("acc_mapper", lang)),
                _dd("mapper_gamemode_label", i18n.MAPPER_MODE_PAIRS, cur_mapper_gm),
                _u("mapper_difficulty"),
                _u("mapper_year"),
                _u("mapper_super_timing"),
                _u("mapper_auto_align"),
                _u("mapper_seed"),
                gr.Accordion.update(label=i18n.L("acc_some", lang)),
                _u("sep_model"),
                _u("gate_threshold"),
                _u("enable_clean"),
                _u("include_interludes"),
                _u("melodic_layout"),
                _u("midi_quantize"),
                _u("midi_alternate"),
                _u("min_vocal_note_ms"),
                _u("interlude_delta"),
                _u("midi_min_hold"),
                gr.Accordion.update(label=i18n.L("acc_osu", lang)),
                _tb("diff_filter", "diff_filter_ph"),
                _u("convert_all_diffs"),
                _u("osu_auto_align"),
                _u("osu_prune_ghosts"),
                _u("no_chords"),
                _u("alternate_streams"),
                _u("quantize_box"),
                _u("chord_window"),
                _u("min_gap"),
                _u("stream_threshold"),
                _u("min_hold"),
                _u("status_log"),
                _u("output_files"),
                _u("vocals_audio"),
                _u("vocals_path_box"),
                _btn("load_latest_btn"),
                _u("mod_video_file"),
                _u("mod_audio_file"),
                _u("mod_ext_dsc_file"),
                _u("mod_exex_dsc_file"),
                _u("mod_cover_file"),
                gr.Accordion.update(label=i18n.L("acc_lyrics", lang)),
                _u("mod_lyrics_file"),
                _tb("mod_lyrics_text", "mod_lyrics_ph"),
                _dd("mod_align_lang", i18n.LYRIC_LANG_PAIRS, cur_align_lang),
                _dd("mod_align_model", i18n.LYRIC_MODEL_PAIRS, cur_align_model),
                _btn("mod_align_btn"),
                _u("mod_auto_align_plain"),
                _u("mod_lyrics_offset"),
                gr.Accordion.update(label=i18n.L("acc_paths", lang)),
                _tb("mod_video_path_txt", "mod_video_path_ph"),
                _tb("mod_audio_path_txt", "mod_audio_path_ph"),
                _u("mod_ext_dsc_txt"),
                _u("mod_exex_dsc_txt"),
                _tb("mod_song_name", "mod_song_name_ph"),
                _tb("mod_song_name_en", "mod_song_name_en_ph"),
                _u("mod_author"),
                _tb("mod_bpm", "mod_bpm_ph"),
                _u("mod_ext_lv"),
                _u("mod_exex_lv"),
                _dd("mod_pack_mode", i18n.MOD_PACK_PAIRS, cur_pack_mode),
                _u("mod_pack_folder"),
                _tb("mod_manual_pv_id", "mod_manual_pv_id_ph"),
                _u("mod_game_dir"),
                _btn("scan_id_btn"),
                _u("mod_export_direct"),
                _u("mod_gen_cover"),
                gr.Accordion.update(label=i18n.L("acc_video", lang)),
                _tb("mod_cover_time", "mod_cover_time_ph"),
                _dd("mod_video_res", i18n.MOD_RES_PAIRS, cur_vid_res),
                _dd("mod_video_bitrate", i18n.MOD_BITRATE_PAIRS, cur_vid_br),
                _u("mod_video_crf"),
                _btn("mod_build_btn"),
                _u("mod_status_log"),
                _u("mod_cover_preview"),
                _u("mod_out_folder_box"),
                _btn("open_mod_folder_btn"),
            )

        ui_lang.change(
            _switch_ui_language,
            inputs=[
                ui_lang,
                audio_mode,
                diva_rhythm_label,
                diva_sensitivity_label,
                diva_slide_label,
                diva_stem_mode_label,
                mapper_gamemode_label,
                mod_align_lang,
                mod_align_model,
                mod_pack_mode,
                mod_video_res,
                mod_video_bitrate,
            ],
            outputs=[
                hero_html,
                footer_html,
                drop_files,
                audio_mode,
                detected_box,
                out_dir_box,
                open_dir_btn,
                run_btn,
                diva_rhythm_label,
                diva_sensitivity_label,
                diva_slide_label,
                diva_chord_bias,
                diva_slide_bias,
                diva_reuse_stage1,
                diva_auto_dual_diff,
                diva_seed,
                acc_stem,
                diva_stem_mode_label,
                diva_custom_vocal_file,
                diva_custom_inst_file,
                acc_tempo,
                manual_bpm_box,
                global_offset_box,
                flying_time_ms,
                export_json,
                bpm_min_box,
                bpm_max_box,
                subdivision_box,
                center_only,
                acc_mapper,
                mapper_gamemode_label,
                mapper_difficulty,
                mapper_year,
                mapper_super_timing,
                mapper_auto_align,
                mapper_seed,
                acc_some,
                sep_model,
                gate_threshold,
                enable_clean,
                include_interludes,
                melodic_layout,
                midi_quantize,
                midi_alternate,
                min_vocal_note_ms,
                interlude_delta,
                midi_min_hold,
                acc_osu,
                diff_filter,
                convert_all_diffs,
                osu_auto_align,
                osu_prune_ghosts,
                no_chords,
                alternate_streams,
                quantize_box,
                chord_window,
                min_gap,
                stream_threshold,
                min_hold,
                status_log,
                output_files,
                vocals_audio,
                vocals_path_box,
                load_latest_btn,
                mod_video_file,
                mod_audio_file,
                mod_ext_dsc_file,
                mod_exex_dsc_file,
                mod_cover_file,
                acc_lyrics,
                mod_lyrics_file,
                mod_lyrics_text,
                mod_align_lang,
                mod_align_model,
                mod_align_btn,
                mod_auto_align_plain,
                mod_lyrics_offset,
                acc_paths,
                mod_video_path_txt,
                mod_audio_path_txt,
                mod_ext_dsc_txt,
                mod_exex_dsc_txt,
                mod_song_name,
                mod_song_name_en,
                mod_author,
                mod_bpm,
                mod_ext_lv,
                mod_exex_lv,
                mod_pack_mode,
                mod_pack_folder,
                mod_manual_pv_id,
                mod_game_dir,
                scan_id_btn,
                mod_export_direct,
                mod_gen_cover,
                acc_video,
                mod_cover_time,
                mod_video_res,
                mod_video_bitrate,
                mod_video_crf,
                mod_build_btn,
                mod_status_log,
                mod_cover_preview,
                mod_out_folder_box,
                open_mod_folder_btn,
            ],
        )

    return demo


def _auto_configure_network_env() -> None:
    """Fast overseas-friendly network check on startup:
    - Keeps official HuggingFace/GitHub endpoints untouched when direct access works (overseas or VPN on).
    - Auto-sets HF_ENDPOINT=https://hf-mirror.com ONLY when huggingface.co is unreachable & hf-mirror.com responds.
    - Warns clearly if BS-Roformer weight isn't cached locally and GitHub is unreachable (prevents silent hang).
    """
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    def _can_reach(url: str, timeout: float = 3.0) -> bool:
        try:
            req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=timeout):
                return True
        except Exception:
            return False

    bs_ckpt = Path.home() / ".cache" / "audio-separator-models" / "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    need_gh = not bs_ckpt.is_file()
    user_hf = os.environ.get("HF_ENDPOINT", "").strip()

    with ThreadPoolExecutor(max_workers=3) as ex:
        fut_hf = None if user_hf else ex.submit(_can_reach, "https://huggingface.co/", 3.0)
        fut_gh = ex.submit(_can_reach, "https://github.com/", 3.0) if need_gh else None
        hf_ok = True if user_hf else bool(fut_hf.result())
        gh_ok = True if not need_gh else bool(fut_gh.result())

    if user_hf:
        print(f"[NetCheck] Respecting custom HF_ENDPOINT={user_hf}", flush=True)
    elif hf_ok:
        print("[NetCheck] Direct HuggingFace OK (using official endpoints).", flush=True)
    else:
        if _can_reach("https://hf-mirror.com/", 3.0):
            os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
            print("[NetCheck] Direct HuggingFace unreachable -> auto-enabled HF_ENDPOINT=https://hf-mirror.com", flush=True)
        else:
            print("[NetCheck] WARNING: Neither huggingface.co nor hf-mirror.com reachable (check network/proxy).", flush=True)

    if need_gh and not gh_ok:
        print(
            "[NetCheck] WARNING: 首次运行需要从 GitHub 下载 BS-Roformer 人声分离模型，当前无法直连 GitHub！\n"
            f"           建议开启代理/加速器后再开始制谱，或手动下载 model_bs_roformer_ep_317_sdr_12.9755.ckpt 放到：\n"
            f"           {bs_ckpt.parent}",
            flush=True,
        )


def _print_weights_status() -> None:
    """Print concise model weight readiness on startup so missing core/optional zips are visible immediately."""
    seen: set[str] = set()
    for label, p in DIVA_RHYTHM_PROFILES.items():
        key = str(p)
        if key in seen:
            continue
        seen.add(key)
        ok = p.is_dir() and ((p / "model.safetensors").is_file() or (p / "pytorch_model.bin").is_file())
        tag = "v2_t0ft (optional)" if "t0ft" in str(p).lower() else "v2_final (core)"
        if ok:
            print(f"[Weights] OK      {tag}: {p}", flush=True)
        elif "t0ft" in str(p).lower():
            print(
                f"[Weights] INFO    {tag} 未安装（不影响默认 v2_final 使用；如需切换该档位，请放入 DIVA_AI_weights_t0ft_optional.zip）",
                flush=True,
            )
        else:
            print(
                f"[Weights] MISSING {tag}: 请从 GitHub Releases 下载 DIVA_AI_weights_core.zip 放入项目根目录！",
                flush=True,
            )
    if DIVA_LAYOUT_CKPT.is_file():
        print(f"[Weights] OK      layout_t0_v1 (core): {DIVA_LAYOUT_CKPT}", flush=True)
    else:
        print(
            "[Weights] MISSING layout_t0_v1 (core): 请从 GitHub Releases 下载 DIVA_AI_weights_core.zip 放入项目根目录！",
            flush=True,
        )


if __name__ == "__main__":
    _print_weights_status()
    _auto_configure_network_env()
    port = find_available_port(7861)
    demo = build_ui()
    demo.queue(4).launch(server_name="127.0.0.1", server_port=port, inbrowser=True, share=False)
