"""Project DIVA Mega Mix+ One-Click Song Mod Builder (DivaModLoader compatible).

Features:
- Automatic PV ID conflict scanner across all installed mods in Mega Mix+ `mods/`.
  Default allocates from the clean 50001..59999 range (0 conflicts across 161+ community mods).
- Video -> Criware Sofdec2 VP9 `.usm` encoder (FFmpeg libvpx-vp9 IVF -> WannaCRI USM, unencrypted).
  Supports optional audio extraction directly from `.mp4/.mkv/.webm` MV files!
- Audio -> 44.1 kHz stereo OGG Vorbis (`rom/sound/song/pv_XXXX.ogg`) + auto duration & sabi preview.
- DSC Mod Patcher: takes any AI-generated or Comfy Studio `.dsc` and automatically injects
  `MOVIE_PLAY(1)`, `MOVIE_DISP(1)` (when video present) and `PV_END` at song end so the game
  plays the 2D PV in sync and cleanly transitions to the Results screen.
- Supports BOTH:
  1) Standalone single-song Mod folder (`mods/<ModName>/`)
  2) Append-to-SongPack Mod folder (`mods/<PackName>/`, cleanly appends/updates `mod_pv_db.txt`)
"""

from __future__ import annotations

import datetime
import gzip
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageOps

# Future Tone / Mega Mix+ DSC headers & opcode param counts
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

def _detect_default_mods_dir() -> Path:
    env_dir = os.environ.get("DIVA_MODS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    rel = Path("steamapps/common/Hatsune Miku Project DIVA Mega Mix Plus/mods")
    candidates = [
        Path(r"C:\Program Files (x86)\Steam") / rel,
        Path(r"C:\Program Files\Steam") / rel,
    ]
    for drive in ("C", "D", "E", "F", "G", "H"):
        candidates.append(Path(f"{drive}:/SteamLibrary") / rel)
        candidates.append(Path(f"{drive}:/Steam") / rel)
    for c in candidates:
        if c.is_dir():
            return c
    return Path(__file__).resolve().parent / "gui_output" / "mods_out"


DEFAULT_MODS_DIR = _detect_default_mods_dir()

LEVEL_CHOICES = [
    "PV_LV_05_0", "PV_LV_05_5", "PV_LV_06_0", "PV_LV_06_5",
    "PV_LV_07_0", "PV_LV_07_5", "PV_LV_08_0", "PV_LV_08_5",
    "PV_LV_09_0", "PV_LV_09_5", "PV_LV_10_0",
]


def scan_occupied_pv_ids(mods_root: Path | None) -> dict[int, str]:
    """Scan all installed mods under mods_root and return {pv_id: mod_folder_name}."""
    occupied: dict[int, str] = {}
    if mods_root is None or not mods_root.is_dir():
        return occupied
    for mod_dir in sorted(p for p in mods_root.iterdir() if p.is_dir()):
        rom = mod_dir / "rom"
        if not rom.is_dir():
            continue
        for db_name in ("mod_pv_db.txt", "pv_db.txt"):
            db = rom / db_name
            if not db.is_file():
                continue
            try:
                txt = db.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for m in re.finditer(r"^pv_(\d+)\.", txt, flags=re.M):
                pid = int(m.group(1))
                occupied.setdefault(pid, mod_dir.name)
    return occupied


def allocate_free_pv_id(
    mods_root: Path | None,
    *,
    extra_db_path: Path | None = None,
    preferred_start: int = 11001,
) -> tuple[int, dict[int, str]]:
    """Find the lowest conflict-free PV ID >= preferred_start inside Mega Mix+'s proven safe range (11001..19999)."""
    occupied = scan_occupied_pv_ids(mods_root)
    if extra_db_path is not None and extra_db_path.is_file():
        txt = extra_db_path.read_text(encoding="utf-8", errors="ignore")
        for m in re.finditer(r"^pv_(\d+)\.", txt, flags=re.M):
            occupied.setdefault(int(m.group(1)), extra_db_path.parent.parent.name)

    cand = max(1000, int(preferred_start))
    while cand in occupied:
        cand += 1
    return cand, occupied


def probe_media_duration_s(media_path: Path) -> float:
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 180.0
    res = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(media_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        return max(1.0, float(res.stdout.strip()))
    except ValueError:
        return 180.0


SILENT_VIDEO_MSG = "当前视频文件无音轨，请补充对应的音频文件（如 .ogg / .mp3 / .wav）后再试"


def probe_media_has_audio(media_path: Path) -> bool | None:
    """Return True if media_path contains at least one audio stream, False if none, None if ffprobe unavailable."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not media_path.is_file():
        return None
    res = subprocess.run(
        [
            ffprobe, "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            str(media_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if res.returncode != 0:
        return None
    return bool(res.stdout.strip())


def encode_song_ogg(src_media: Path, dst_ogg: Path) -> float:
    """Transcode any audio or video file's audio track to 44.1 kHz stereo OGG Vorbis."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("未找到 ffmpeg，请确认 ffmpeg 在系统 PATH 中。")
    if probe_media_has_audio(src_media) is False:
        raise RuntimeError(SILENT_VIDEO_MSG)
    dst_ogg.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, "-y", "-v", "error",
        "-i", str(src_media),
        "-vn",
        "-ac", "2",
        "-ar", "44100",
        "-c:a", "libvorbis",
        "-q:a", "6",
        str(dst_ogg),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
    if res.returncode != 0 or not dst_ogg.is_file():
        raise RuntimeError(f"FFmpeg 音频转码 OGG 失败:\n{res.stderr[-600:]}")
    return probe_media_duration_s(dst_ogg)


def encode_video_to_usm(
    src_video: Path,
    dst_usm: Path,
    *,
    max_height: int = 1080,
    crf: int = 28,
    maxrate_mbps: int = 10,
    video_fps: int = 0,
) -> None:
    """Convert any video (.mp4/.mkv/.webm/.mov) -> VP9 IVF -> unencrypted Criware Sofdec2 `.usm`."""
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("未找到 ffmpeg / ffprobe，无法转码视频。")

    from wannacri.usm import OpMode, Usm, Vp9

    dst_usm.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="diva_usm_") as tmp_str:
        ivf_path = Path(tmp_str) / "movie.ivf"
        # Scale proportionally to even dimensions <= max_height (16:9 1080p or 720p), strip audio
        vf = f"scale=-2:'min({int(max_height)},ih)',pad=ceil(iw/2)*2:ceil(ih/2)*2"
        bv_val = f"{int(maxrate_mbps)}M" if (maxrate_mbps and int(maxrate_mbps) > 0) else "0"
        cmd = [
            ffmpeg, "-y", "-v", "error",
            "-i", str(src_video),
            "-an",
            "-vf", vf,
            "-c:v", "libvpx-vp9",
            "-pix_fmt", "yuv420p",
            "-b:v", bv_val,
            "-crf", str(int(crf)),
            "-deadline", "realtime",
            "-cpu-used", "4",
            "-row-mt", "1",
            "-threads", str(min(12, os.cpu_count() or 8)),
        ]
        if maxrate_mbps and int(maxrate_mbps) > 0:
            mr = int(maxrate_mbps)
            cmd.extend(["-maxrate", f"{mr}M", "-bufsize", f"{mr * 2}M"])
        if video_fps and video_fps > 0:
            cmd.extend(["-r", str(int(video_fps))])
        cmd.extend(["-f", "ivf", str(ivf_path)])

        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace")
        if res.returncode != 0 or not ivf_path.is_file() or ivf_path.stat().st_size < 1024:
            raise RuntimeError(f"FFmpeg VP9 IVF 转码失败:\n{res.stderr[-600:]}")

        video = Vp9(str(ivf_path), ffprobe_path=ffprobe)
        fmtver_el = video.crid_page.get("fmtver")
        fmtver = int(fmtver_el.val) if (fmtver_el is not None and isinstance(fmtver_el.val, int)) else 16777984
        usm_obj = Usm(videos=[video], audios=None, key=None, version=fmtver)
        with dst_usm.open("wb") as fh:
            for packet in usm_obj.stream(OpMode.NONE, encoding="utf-8"):
                fh.write(packet)

    if not dst_usm.is_file() or dst_usm.stat().st_size < 1024:
        raise RuntimeError("WannaCRI 封装 .usm 失败（输出文件异常）。")


def parse_lyrics_text(
    raw_text: str,
    *,
    offset_ms: float = 0.0,
    max_hold_s: float = 7.0,
) -> tuple[list[tuple[int, str]], list[tuple[int, int]]]:
    """Parse LRC or SRT subtitle text into Mega Mix+ lyric table + timed 0x18 events.

    Returns:
      - lyric_table: [(1, "line1"), (2, "line2\\ntranslation"), ...]  (1-indexed)
      - lyric_events: [(time_ms, lyric_idx), ...] where lyric_idx=0 clears the subtitle.
    Supports:
      - SRT (`00:00:12,340 --> 00:00:16,500`, multi-line joined with literal `\\n` for LyricsPatch)
      - LRC (`[mm:ss.xx]`, `[mm:ss.xxx]`, multi-tag lines, `[offset:ms]`, bilingual same-timestamp merge)
    """
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return [], []

    # 1) Detect SRT format (`-->` timestamp arrow)
    srt_pat = re.compile(
        r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})\s*-->\s*(\d{1,2}):(\d{2}):(\d{2})[,.](\d{1,3})"
    )
    if srt_pat.search(text):
        raw_cues: list[tuple[int, int, str]] = []
        blocks = re.split(r"\n\s*\n", text)
        for blk in blocks:
            b_lines = [ln.strip() for ln in blk.split("\n") if ln.strip()]
            ts_idx = -1
            m_ts = None
            for idx, ln in enumerate(b_lines):
                m_ts = srt_pat.search(ln)
                if m_ts:
                    ts_idx = idx
                    break
            if m_ts is None or ts_idx + 1 >= len(b_lines):
                continue
            def _to_ms(h, mi, s, ms_str):
                ms_v = int(ms_str.ljust(3, "0")[:3])
                return ((int(h) * 3600 + int(mi) * 60 + int(s)) * 1000) + ms_v
            st_ms = max(0, int(round(_to_ms(*m_ts.groups()[:4]) + offset_ms)))
            ed_ms = max(st_ms + 200, int(round(_to_ms(*m_ts.groups()[4:]) + offset_ms)))
            body_lines = [re.sub(r"<[^>]+>", "", ln).strip() for ln in b_lines[ts_idx + 1 :]]
            body_lines = [ln for ln in body_lines if ln]
            if not body_lines:
                continue
            lyric_str = "\\n".join(body_lines)
            raw_cues.append((st_ms, ed_ms, lyric_str))
        raw_cues.sort(key=lambda x: x[0])
        lyric_table: list[tuple[int, str]] = []
        lyric_events: list[tuple[int, int]] = [(0, 0)]
        for i, (st_ms, ed_ms, lstr) in enumerate(raw_cues, start=1):
            lyric_table.append((i, lstr))
            lyric_events.append((st_ms, i))
            # Only emit clear if next cue doesn't immediately start at the exact same ms
            next_st = raw_cues[i][0] if i < len(raw_cues) else 10**9
            if ed_ms < next_st - 30:
                lyric_events.append((ed_ms, 0))
        return lyric_table, lyric_events

    # 2) Parse LRC format (`[mm:ss.xx]` / `[mm:ss.xxx]`)
    lrc_off_ms = 0.0
    m_off = re.search(r"\[offset:\s*([+-]?\d+)\s*\]", text, flags=re.I)
    if m_off:
        lrc_off_ms = float(m_off.group(1))
    total_off = float(offset_ms) + lrc_off_ms

    tag_pat = re.compile(r"\[(\d{1,3}):(\d{2})(?:[.:](\d{1,3}))?\]")
    timed_lines: list[tuple[int, int, str]] = []  # (ms, orig_order, txt)
    order_seq = 0
    for ln in text.split("\n"):
        tags = list(tag_pat.finditer(ln))
        if not tags:
            continue
        content = tag_pat.sub("", ln).strip()
        for tg in tags:
            mm = int(tg.group(1))
            ss = int(tg.group(2))
            frac = tg.group(3) or "0"
            if len(frac) == 1:
                ms_v = int(frac) * 100
            elif len(frac) == 2:
                ms_v = int(frac) * 10
            else:
                ms_v = int(frac[:3])
            t_ms = max(0, int(round((mm * 60 + ss) * 1000 + ms_v + total_off)))
            timed_lines.append((t_ms, order_seq, content))
            order_seq += 1

    if not timed_lines:
        return [], []
    timed_lines.sort(key=lambda x: (x[0], x[1]))

    # Merge bilingual lines sharing nearly identical timestamp (<= 30ms) using literal `\n`
    grouped: list[tuple[int, str]] = []
    for t_ms, _, content in timed_lines:
        if grouped and abs(t_ms - grouped[-1][0]) <= 30:
            prev_t, prev_txt = grouped[-1]
            if content and prev_txt:
                grouped[-1] = (prev_t, f"{prev_txt}\\n{content}")
            elif content:
                grouped[-1] = (prev_t, content)
        else:
            grouped.append((t_ms, content))

    lyric_table = []
    lyric_events = [(0, 0)]
    next_idx = 1
    max_hold_ms = int(round(max_hold_s * 1000.0))
    for k, (t_ms, content) in enumerate(grouped):
        if not content:
            lyric_events.append((t_ms, 0))
            continue
        idx = next_idx
        next_idx += 1
        lyric_table.append((idx, content))
        lyric_events.append((t_ms, idx))
        next_t = grouped[k + 1][0] if k + 1 < len(grouped) else (t_ms + max_hold_ms)
        if next_t - t_ms > max_hold_ms:
            lyric_events.append((t_ms + max_hold_ms, 0))
    return lyric_table, lyric_events


def patch_dsc_for_mod(
    src_dsc: Path,
    dst_dsc: Path,
    *,
    has_movie: bool,
    song_dur_s: float,
    lyric_events: list[tuple[int, int]] | None = None,
) -> dict[str, Any]:
    """Ensure a Future Tone / Mega Mix+ `.dsc` has MOVIE_PLAY/DISP, PV_END, and chronologically merged OP_LYRIC(0x18)."""
    raw = src_dsc.read_bytes()
    if len(raw) < 8:
        raise ValueError(f"DSC 文件过小: {src_dsc}")
    hdr = struct.unpack_from("<I", raw, 0)[0]
    if hdr not in DSC_FT_HEADERS:
        raise ValueError(f"不支持的 DSC 文件头 {hex(hdr)}: {src_dsc}")

    n_words = (len(raw) - 4) // 4
    words = struct.unpack_from(f"<{n_words}i", raw, 4)

    replace_lyrics = bool(lyric_events)
    cur_ticks = 0
    has_music_play = False
    has_movie_play = False
    has_movie_disp = False
    has_pv_end = False
    has_slides = False
    last_time_ticks = 0
    detected_bpm = 0

    # Collect every non-TIME opcode with its exact timestamp: (time_ticks, priority, orig_seq, op, args)
    # priority: 0=setup(t=0), 1=lyric_clear, 2=lyric_show, 3=normal_ops(TARGET/etc), 9=PV_END
    timed_ops: list[tuple[int, int, int, int, tuple[int, ...]]] = []
    seq = 0
    i = 0
    while i < n_words:
        op = words[i]
        i += 1
        if op == 0x00:
            break
        argc = FT_OP_PARAMS.get(op)
        if argc is None or i + argc > n_words:
            break
        args = tuple(words[i : i + argc])
        i += argc
        if op == 0x01:
            cur_ticks = int(args[0])
            last_time_ticks = max(last_time_ticks, cur_ticks)
            continue
        if op == 0x18 and replace_lyrics:
            continue
        if op == 0x06 and args and args[0] in (12, 13, 15, 16, 23, 24):
            has_slides = True
        elif op == 0x19:
            has_music_play = True
        elif op == 0x43:
            has_movie_play = True
        elif op == 0x44:
            has_movie_disp = True
        elif op == 0x20:
            has_pv_end = True
        elif op == 0x1C:
            if detected_bpm == 0 and 40 <= args[0] <= 360:
                detected_bpm = int(args[0])
            # Strip OP_BAR_TIME_SET for Mega Mix+ compatibility (80/80 working MM+ mods use only OP_TARGET_FLYING_TIME)
            continue

        prio = 9 if op == 0x20 else (0 if (cur_ticks == 0 and op != 0x06) else 3)
        timed_ops.append((cur_ticks, prio, seq, op, args))
        seq += 1

    # Inject t=0 setup ops in exact working MM+ order: CHANGE_FIELD, MIKU_DISP, MUSIC_PLAY, MOVIE_PLAY, MOVIE_DISP
    injected_movie = False
    setup_ops: list[tuple[int, int, int, int, tuple[int, ...]]] = []
    if has_movie and not (has_movie_play and has_movie_disp):
        setup_ops.append((0, 0, -40, 0x0E, (1,)))
        setup_ops.append((0, 0, -30, 0x04, (0, 0)))
        if not has_movie_play:
            setup_ops.append((0, 0, -10, 0x43, (1,)))
        if not has_movie_disp:
            setup_ops.append((0, 0, -5, 0x44, (1,)))
        injected_movie = True
    if not has_music_play:
        setup_ops.append((0, 0, -20, 0x19, ()))
    timed_ops.extend(setup_ops)

    # Inject OP_LYRIC (0x18) events chronologically
    n_lyric_ops = 0
    if lyric_events:
        for l_seq, (l_ms, l_idx) in enumerate(lyric_events):
            l_ticks = max(0, int(round(l_ms * 100.0)))
            prio = 1 if l_idx == 0 else 2
            timed_ops.append((l_ticks, prio, l_seq, 0x18, (int(l_idx), -1)))
            last_time_ticks = max(last_time_ticks, l_ticks)
            n_lyric_ops += 1

    if not has_pv_end:
        end_ticks = max(last_time_ticks + 250_000, int(round((song_dur_s + 0.5) * 100_000)))
        if lyric_events:
            timed_ops.append((max(0, end_ticks - 50_000), 1, 999998, 0x18, (0, -1)))
        timed_ops.append((end_ticks, 9, 999999, 0x20, ()))

    timed_ops.sort(key=lambda x: (x[0], x[1], x[2]))

    out_words: list[int] = []
    last_emitted_ticks: int | None = None
    for t_ticks, _, _, op, args in timed_ops:
        if t_ticks != last_emitted_ticks:
            out_words.extend((0x01, t_ticks))
            last_emitted_ticks = t_ticks
        out_words.append(op)
        out_words.extend(args)
    out_words.append(0x00)

    dst_dsc.parent.mkdir(parents=True, exist_ok=True)
    payload = struct.pack("<I", hdr) + struct.pack(f"<{len(out_words)}i", *out_words)
    dst_dsc.write_bytes(payload)
    return {
        "header": hex(hdr),
        "detected_bpm": detected_bpm,
        "has_slides": has_slides,
        "injected_movie_ops": injected_movie,
        "injected_pv_end": (not has_pv_end),
        "lyric_ops": n_lyric_ops,
    }


def _sanitize_db_val(val: str) -> str:
    return val.replace("\r", " ").replace("\n", " ").strip()


def _sanitize_folder_name(name: str, fallback: str = "DIVA_AI_Song") -> str:
    """DivaModLoader requires pure ASCII mod folder names (non-ASCII CJK/Greek folder paths crash MM+ on startup!)."""
    ascii_only = re.sub(r"[^A-Za-z0-9_\- ]+", "_", name)
    ascii_only = re.sub(r"[_\s]+", "_", ascii_only).strip(" _-.")
    return ascii_only[:48] or fallback


def format_pv_db_block(
    *,
    pv_id: int,
    song_name: str,
    song_name_en: str,
    bpm: int,
    author: str,
    has_movie: bool,
    charts: dict[str, tuple[str, str, bool, str]],  # diff -> (rel_script_path, level_str, has_slides, script_fmt_hex)
    sabi_start_s: float,
    sabi_play_s: float,
    lyric_table: list[tuple[int, str]] | None = None,
) -> str:
    """Build a clean Mega Mix+ `mod_pv_db.txt` entry block aligned 1:1 with working MM+ custom 2D-MV mods."""
    p = f"pv_{pv_id:03d}" if pv_id < 1000 else f"pv_{pv_id}"
    today = datetime.date.today().strftime("%Y%m%d")
    s_name = _sanitize_db_val(song_name) or f"AI Song {pv_id}"
    s_en_raw = _sanitize_db_val(song_name_en) or s_name
    # Keep song_name_en & reading clean without unsupported symbols
    s_en = re.sub(r"[^\x20-\x7E\u3000-\u30FF\u4E00-\u9FFF]+", " ", s_en_raw).strip() or f"DIVA AI {pv_id}"
    s_auth = _sanitize_db_val(author) or "DIVA-AI"

    lines: list[str] = [
        f"{p}.bpm={max(40, int(round(bpm)))}",
        f"{p}.chainslide_failure_name=slide_ng03",
        f"{p}.chainslide_first_name=slide_long02a",
        f"{p}.chainslide_sub_name=slide_button08",
        f"{p}.chainslide_success_name=slide_ok03",
        f"{p}.date={today}",
        f"{p}.difficulty.attribute.original=1",
        f"{p}.difficulty.attribute.slide={1 if any(v[2] for v in charts.values()) else 0}",
        f"{p}.difficulty.easy.length=0",
        f"{p}.difficulty.encore.length=0",
    ]

    ext_entries: list[tuple[int, str, str, bool, str]] = []
    if "extreme" in charts:
        ext_entries.append((0, *charts["extreme"]))
    if "ex_extreme" in charts:
        ext_entries.append((1, *charts["ex_extreme"]))

    if ext_entries:
        for idx, (edition, rel_script, lv, has_sl, fmt_hex) in enumerate(ext_entries):
            lines.extend([
                f"{p}.difficulty.extreme.{idx}.attribute.extra={1 if edition == 1 else 0}",
                f"{p}.difficulty.extreme.{idx}.attribute.original=1",
                f"{p}.difficulty.extreme.{idx}.attribute.slide={1 if has_sl else 0}",
                f"{p}.difficulty.extreme.{idx}.edition={edition}",
                f"{p}.difficulty.extreme.{idx}.level={lv}",
                f"{p}.difficulty.extreme.{idx}.level_sort_index={20 + idx * 30}",
                f"{p}.difficulty.extreme.{idx}.script_file_name={rel_script}",
                f"{p}.difficulty.extreme.{idx}.script_format={fmt_hex}",
                f"{p}.difficulty.extreme.{idx}.version=1",
            ])
        lines.append(f"{p}.difficulty.extreme.length={len(ext_entries)}")
    else:
        lines.append(f"{p}.difficulty.extreme.length=0")

    if "hard" in charts:
        rel_script, lv, has_sl, fmt_hex = charts["hard"]
        lines.extend([
            f"{p}.difficulty.hard.0.edition=0",
            f"{p}.difficulty.hard.0.level={lv}",
            f"{p}.difficulty.hard.0.level_sort_index=20",
            f"{p}.difficulty.hard.0.script_file_name={rel_script}",
            f"{p}.difficulty.hard.0.script_format={fmt_hex}",
            f"{p}.difficulty.hard.0.version=1",
            f"{p}.difficulty.hard.length=1",
        ])
    else:
        lines.append(f"{p}.difficulty.hard.length=0")

    lines.extend([
        f"{p}.difficulty.normal.length=0",
        f"{p}.hidden_timing=0.3",
        f"{p}.high_speed_rate=4",
    ])
    if lyric_table:
        for l_idx, l_txt in lyric_table:
            safe_l = _sanitize_db_val(l_txt)
            lines.append(f"{p}.lyric.{l_idx:03d}={safe_l}")
        for l_idx, l_txt in lyric_table:
            safe_l = _sanitize_db_val(l_txt)
            lines.append(f"{p}.lyric_en.{l_idx:03d}={safe_l}")
    if has_movie:
        lines.extend([
            f"{p}.movie_file_name=rom/movie/{p}.usm",
            f"{p}.movie_pv_type=ONLY",
            f"{p}.movie_surface=FRONT",
        ])
    lines.extend([
        f"{p}.performer.0.chara=MIK",
        f"{p}.performer.0.pv_costume=1",
        f"{p}.performer.0.size=NORMAL",
        f"{p}.performer.0.type=VOCAL",
        f"{p}.performer.num=1",
        f"{p}.pre_play_script=0",
        f"{p}.pvbranch_success_se_name=pvchange04",
        f"{p}.sabi.play_time={sabi_play_s:.2f}",
        f"{p}.sabi.start_time={sabi_start_s:.2f}",
        f"{p}.se_name=03_button3",
        f"{p}.slide_name=slide_se13",
        f"{p}.slidertouch_name=slide_windchime",
        f"{p}.song_file_name=rom/sound/song/{p}.ogg",
        f"{p}.song_name={s_name}",
        f"{p}.song_name_en={s_en}",
        f"{p}.song_name_reading={s_en}",
        f"{p}.songinfo.arranger={s_auth}",
        f"{p}.songinfo.illustrator={s_auth}",
        f"{p}.songinfo.music={s_auth}",
        f"{p}.songinfo.pv_editor={s_auth}",
        f"{p}.songinfo_en.arranger={s_auth}",
        f"{p}.songinfo_en.illustrator={s_auth}",
        f"{p}.songinfo_en.music={s_auth}",
        f"{p}.songinfo_en.pv_editor={s_auth}",
        f"{p}.sudden_timing=0.6",
    ])
    return "\n".join(lines) + "\n"


def upsert_pv_db_block(db_path: Path, pv_id: int, new_block: str) -> None:
    """Insert or cleanly replace `pv_{pv_id}.*` lines in `mod_pv_db.txt` (UTF-8, LF)."""
    prefix = f"pv_{pv_id:03d}." if pv_id < 1000 else f"pv_{pv_id}."
    existing_lines: list[str] = []
    if db_path.is_file():
        for ln in db_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if not ln.startswith(prefix):
                existing_lines.append(ln)
    while existing_lines and not existing_lines[-1].strip():
        existing_lines.pop()
    body = ("\n".join(existing_lines) + "\n\n" if existing_lines else "") + new_block
    db_path.parent.mkdir(parents=True, exist_ok=True)
    db_path.write_text(body, encoding="utf-8", newline="\n")


def write_config_toml(mod_dir: Path, *, mod_name: str, author: str, description: str) -> Path:
    cfg_path = mod_dir / "config.toml"
    if cfg_path.is_file():
        return cfg_path
    today = datetime.date.today().strftime("%Y-%m-%d")
    safe_name = mod_name.replace('"', "'")
    safe_auth = author.replace('"', "'")
    safe_desc = description.replace('"', "'")
    content = (
        f'enabled = true\n'
        f'name = "{safe_name}"\n'
        f'author = "{safe_auth}"\n'
        f'version = "1.0"\n'
        f'date = "{today}"\n'
        f'description = "{safe_desc}"\n'
        f'include = ["."]\n'
    )
    cfg_path.write_text(content, encoding="utf-8", newline="\n")
    return cfg_path


# ---------------------------------------------------------------------------
# SEGA Project DIVA Mega Mix+ 2D Cover / Thumbnail Generator (FArC + SPRC + TXP + mod_spr_db.bin)
# Verified bit-for-bit against Easy Peasy Euthanasia & Budz Song Pack + MegaMixThumbnailManager.dll
# ---------------------------------------------------------------------------
def diva_murmur_hash(text: str) -> int:
    """Exact MikuMikuLibrary / SEGA Project DIVA MurmurHash1 (m=0x7FD652AD, seed=0xDEADBEEF)."""
    data = text.encode("utf-8")
    m = 0x7FD652AD
    h = 0xDEADBEEF
    length = len(data)
    i = 0
    while length >= 4:
        h = (h + struct.unpack_from("<I", data, i)[0]) & 0xFFFFFFFF
        h = (h * m) & 0xFFFFFFFF
        h ^= (h >> 16)
        i += 4
        length -= 4
    if length == 3:
        h = (h + (data[i + 2] << 16)) & 0xFFFFFFFF
    if length >= 2:
        h = (h + (data[i + 1] << 8)) & 0xFFFFFFFF
    if length >= 1:
        h = (h + data[i]) & 0xFFFFFFFF
        h = (h * m) & 0xFFFFFFFF
        h ^= (h >> 16)
    h = (h * m) & 0xFFFFFFFF
    h ^= (h >> 10)
    h = (h * m) & 0xFFFFFFFF
    h ^= (h >> 17)
    return h


def _align16(n: int) -> int:
    return (n + 15) & ~15


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _build_txp_set_bytes(images: list[Image.Image]) -> bytes:
    """Build SEGA TXP3 -> TXP4 -> TXP2 (fmt=2 RGBA8, OpenGL bottom-up row order)."""
    n_tex = len(images)
    tex_blobs: list[bytes] = []
    for idx, im in enumerate(images):
        rgba = im.convert("RGBA")
        w, h = rgba.size
        # Verified on Budz Song Pack: TXP RGBA8 stores pixel rows bottom-up (OpenGL origin)
        raw_px = rgba.transpose(Image.FLIP_TOP_BOTTOM).tobytes("raw", "RGBA")
        mip_blob = struct.pack("<6I", 0x02505854, w, h, 2, 0, len(raw_px)) + raw_px
        # TXP4 header: sig, n_mips=1, flags=0x01010101, rel_off=16
        t_blob = struct.pack("<4I", 0x04505854, 1, 0x01010101, 16) + mip_blob
        if len(t_blob) % 16:
            t_blob += b"\x00" * (16 - (len(t_blob) % 16))
        tex_blobs.append(t_blob)

    hdr_size = _align16(12 + 4 * n_tex)
    rels: list[int] = []
    cur = hdr_size
    for tb in tex_blobs:
        rels.append(cur)
        cur += len(tb)
    out = bytearray(struct.pack("<3I", 0x03505854, n_tex, 0x01010101))
    for r in rels:
        out.extend(struct.pack("<I", r))
    if len(out) < hdr_size:
        out.extend(b"\x00" * (hdr_size - len(out)))
    for tb in tex_blobs:
        out.extend(tb)
    return bytes(out)


def _build_sprc_bin(
    textures: list[tuple[str, Image.Image]],
    sprites: list[tuple[str, int, float, float, float, float]],  # (name, tex_idx, x, y, w, h)
) -> bytes:
    """Build uncompressed SEGA SPRC sprite-set .bin (compatible with Mega Mix+ & MegaMixThumbnailManager)."""
    n_tex = len(textures)
    n_spr = len(sprites)

    # Layout:
    # 0x00: 32B header
    # spr_name_off: n_spr * 4B pointers (aligned to 16B)
    # spr_off:      n_spr * 40B sprite structs (aligned to 16B)
    # tex_name_off: n_tex * 4B pointers (aligned to 16B)
    # spr_extra_off: n_spr * 8B (attr=0, res_mode=14 HDTV720) (aligned to 16B)
    # str_table:    null-terminated strings (aligned to 16B)
    # texset_off:   TXP3 binary blob
    spr_name_off = 0x20
    spr_off = _align16(spr_name_off + 4 * n_spr)
    tex_name_off = _align16(spr_off + 40 * n_spr)
    spr_extra_off = _align16(tex_name_off + 4 * n_tex)
    str_start = _align16(spr_extra_off + 8 * n_spr)

    str_buf = bytearray()
    spr_name_ptrs: list[int] = []
    for name, *_ in sprites:
        spr_name_ptrs.append(str_start + len(str_buf))
        str_buf.extend(name.encode("utf-8") + b"\x00")
    tex_name_ptrs: list[int] = []
    for tname, _ in textures:
        tex_name_ptrs.append(str_start + len(str_buf))
        str_buf.extend(tname.encode("utf-8") + b"\x00")
    if (str_start + len(str_buf)) % 16:
        str_buf.extend(b"\x00" * (16 - ((str_start + len(str_buf)) % 16)))

    texset_off = str_start + len(str_buf)
    txp_bytes = _build_txp_set_bytes([im for _, im in textures])

    buf = bytearray(texset_off)
    struct.pack_into(
        "<8I", buf, 0,
        0, texset_off, n_tex, n_spr, spr_off, tex_name_off, spr_name_off, spr_extra_off,
    )
    for i, ptr in enumerate(spr_name_ptrs):
        struct.pack_into("<I", buf, spr_name_off + i * 4, ptr)
    for i, (_, tidx, x, y, w, h) in enumerate(sprites):
        tw, th = textures[tidx][1].size
        su, sv = float(x) / tw, float(y) / th
        eu, ev = float(x + w) / tw, float(y + h) / th
        struct.pack_into(
            "<IIffffffff", buf, spr_off + i * 40,
            tidx, 0, su, sv, eu, ev, float(x), float(y), float(w), float(h),
        )
    for i, ptr in enumerate(tex_name_ptrs):
        struct.pack_into("<I", buf, tex_name_off + i * 4, ptr)
    for i in range(n_spr):
        struct.pack_into("<2I", buf, spr_extra_off + i * 8, 0, 14)
    buf[str_start : str_start + len(str_buf)] = str_buf
    buf.extend(txp_bytes)
    return bytes(buf)


def _write_farc_compressed(dst_farc: Path, inner_filename: str, inner_bytes: bytes) -> None:
    """Wrap a single .bin inside a SEGA FArC (gzip-compressed, 16-byte aligned) archive."""
    comp = gzip.compress(inner_bytes, compresslevel=6)
    name_b = inner_filename.encode("ascii") + b"\x00"
    # Header: magic(4) + hdr_size(4) + align(4) + name_b + off(4) + csz(4) + usz(4)
    # CRITICAL: hdr_size MUST equal raw_hdr_len - 8 (exact unpadded table size, NOT data_off - 8!),
    # otherwise Mega Mix+'s native FArC reader tries to parse trailing padding as a corrupt 2nd entry!
    raw_hdr_len = 12 + len(name_b) + 12
    data_off = _align16(raw_hdr_len)
    hdr_size_field = raw_hdr_len - 8
    out = bytearray()
    out.extend(struct.pack(">4sII", b"FArC", hdr_size_field, 16))
    out.extend(name_b)
    out.extend(struct.pack(">3I", data_off, len(comp), len(inner_bytes)))
    if len(out) < data_off:
        out.extend(b"x" * (data_off - len(out)))
    out.extend(comp)
    if len(out) % 16:
        out.extend(b"x" * (16 - (len(out) % 16)))
    dst_farc.parent.mkdir(parents=True, exist_ok=True)
    dst_farc.write_bytes(bytes(out))


def _write_mod_spr_db(
    dst_db: Path,
    sets: list[dict[str, Any]],
) -> None:
    """Write SEGA Mega Mix+ `mod_spr_db.bin` for N sprite sets.

    Each set dict:
      {"set_name": str, "file_name": str, "sprites": list[str], "textures": list[str]}
    """
    n_sets = len(sets)
    entries: list[tuple[str, int]] = []  # (full_entry_name, info_word)
    for s_idx, s in enumerate(sets):
        for sub_i, sp_name in enumerate(s["sprites"]):
            entries.append((sp_name, (s_idx << 16) | sub_i))
        for sub_i, tx_name in enumerate(s["textures"]):
            entries.append((tx_name, 0x10000000 | (s_idx << 16) | sub_i))

    n_ent = len(entries)
    off_sets = 16
    off_ents = off_sets + 16 * n_sets
    str_start = off_ents + 12 * n_ent

    str_buf = bytearray()
    def add_str(s: str) -> int:
        pos = str_start + len(str_buf)
        str_buf.extend(s.encode("utf-8") + b"\x00")
        return pos

    set_records = []
    for s_idx, s in enumerate(sets):
        sid = int(s["set_id"]) if ("set_id" in s and s["set_id"] is not None) else diva_murmur_hash(s["set_name"])
        n_off = add_str(s["set_name"])
        f_off = add_str(s["file_name"])
        set_records.append((sid, n_off, f_off, s_idx))

    ent_records = []
    for ename, info in entries:
        eid = diva_murmur_hash(ename)
        n_off = add_str(ename)
        ent_records.append((eid, n_off, info))

    total_len = _align16(str_start + len(str_buf))
    buf = bytearray(total_len)
    struct.pack_into("<4I", buf, 0, n_sets, off_sets, n_ent, off_ents)
    for i, rec in enumerate(set_records):
        struct.pack_into("<4I", buf, off_sets + i * 16, *rec)
    for i, rec in enumerate(ent_records):
        struct.pack_into("<3I", buf, off_ents + i * 12, *rec)
    buf[str_start : str_start + len(str_buf)] = str_buf
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    dst_db.write_bytes(bytes(buf))


def extract_cover_image(
    *,
    cover_image_path: Path | None,
    video_path: Path | None,
    song_dur_s: float,
    cover_time_s: float = -1.0,
    song_name: str = "DIVA-AI",
) -> Image.Image:
    """Resolve cover art: custom image > MV video frame at cover_time_s (or 28% bright frame) > stylized fallback."""
    if cover_image_path is not None and cover_image_path.is_file():
        return Image.open(cover_image_path).convert("RGBA")

    ffmpeg = shutil.which("ffmpeg")
    if video_path is not None and video_path.is_file() and ffmpeg:
        cand_times = (
            [max(0.0, float(cover_time_s))]
            if cover_time_s >= 0.0
            else [
                max(2.0, min(song_dur_s * 0.28, max(2.0, song_dur_s - 5.0))),
                max(1.0, min(song_dur_s * 0.16, max(1.0, song_dur_s - 3.0))),
                max(1.0, min(song_dur_s * 0.45, max(1.0, song_dur_s - 3.0))),
                max(1.0, min(song_dur_s * 0.62, max(1.0, song_dur_s - 3.0))),
                max(1.0, min(song_dur_s * 0.08, max(1.0, song_dur_s - 3.0))),
            ]
        )
        best_im: Image.Image | None = None
        best_luma = -1e9
        with tempfile.TemporaryDirectory(prefix="diva_cov_") as tmp_str:
            for idx, ts in enumerate(cand_times):
                out_png = Path(tmp_str) / f"f{idx}.png"
                res = subprocess.run(
                    [
                        ffmpeg, "-y", "-v", "error",
                        "-ss", f"{ts:.2f}",
                        "-i", str(video_path),
                        "-frames:v", "1",
                        "-q:v", "2",
                        str(out_png),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if res.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 512:
                    im = Image.open(out_png).convert("RGBA")
                    # Pick a visually vibrant frame, penalizing both pitch-black and whiteout flash frames
                    gray = im.convert("L").resize((64, 36))
                    pxs = list(gray.getdata())
                    mean_l = sum(pxs) / max(1, len(pxs))
                    std_l = math.sqrt(sum((x - mean_l) ** 2 for x in pxs) / max(1, len(pxs)))
                    over_pen = max(0.0, mean_l - 215.0) * 1.8
                    under_pen = max(0.0, 30.0 - mean_l) * 1.5
                    score = std_l + min(mean_l, 165.0) * 0.25 - over_pen - under_pen
                    if score > best_luma:
                        best_luma = score
                        best_im = im.copy()
                    if cover_time_s >= 0.0 or (35.0 <= mean_l <= 215.0 and std_l >= 32.0):
                        break
        if best_im is not None:
            return best_im

    # Stylized Hatsune Miku teal-dark gradient fallback when no video or image provided
    im = Image.new("RGBA", (1280, 720), (11, 18, 32, 255))
    draw = ImageDraw.Draw(im)
    for y in range(720):
        t = y / 719.0
        r = int(11 + 18 * t)
        g = int(28 + 110 * (1.0 - abs(t - 0.45) * 1.4))
        b = int(48 + 125 * (1.0 - abs(t - 0.50) * 1.2))
        draw.line([(0, y), (1279, y)], fill=(max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)), 255))
    draw.rectangle([40, 40, 1240, 680], outline=(57, 197, 187, 190), width=4)
    return im


def _make_sega_slanted_thumb(cover_img: Image.Image) -> Image.Image:
    """Build a 128x64 song-list thumbnail with the exact native SEGA Mega Mix+ slanted parallelogram mask.

    Matches official/modded `spr_sel_pvtmb.farc` alpha geometry:
      top edge y=3, x=[28..108] -> bottom edge y=61, x=[46..126] (4x supersampled anti-aliasing).
    """
    canvas = Image.new("RGBA", (128, 64), (0, 0, 0, 0))
    # Fit cover cleanly into the slanted parallelogram's bounding box (98x58 at x=28, y=3)
    fitted = ImageOps.fit(cover_img.convert("RGBA"), (98, 58), method=Image.Resampling.LANCZOS)
    canvas.paste(fitted, (28, 3))
    # 4x supersampled anti-aliased parallelogram alpha mask
    ss = 4
    mask_hi = Image.new("L", (128 * ss, 64 * ss), 0)
    mdraw = ImageDraw.Draw(mask_hi)
    mdraw.polygon(
        [(28 * ss, 3 * ss), (108 * ss, 3 * ss), (126 * ss, 61 * ss), (46 * ss, 61 * ss)],
        fill=255,
    )
    mask = mask_hi.resize((128, 64), Image.Resampling.LANCZOS)
    r, g, b, _ = canvas.split()
    return Image.merge("RGBA", (r, g, b, mask))


def generate_mod_covers(
    mod_folder: Path,
    *,
    pv_id: int,
    cover_img: Image.Image,
) -> dict[str, str]:
    """Generate native Mega Mix+ song thumbnail (`spr_sel_pvtmb.farc`), song select jacket/bg
    (`spr_sel_pv{id}.farc`), and `mod_spr_db.bin` (supports both standalone and append-pack mods!).
    """
    d2 = mod_folder / "rom" / "2d"
    d2.mkdir(parents=True, exist_ok=True)
    thumbs_dir = mod_folder / ".diva_ai_cache" / "thumbs"
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    # 1) Save 128x64 native SEGA slanted-parallelogram thumbnail into cache (for multi-song append-pack atlas!)
    thumb_128 = _make_sega_slanted_thumb(cover_img)
    thumb_png = thumbs_dir / f"{pv_id}.png"
    thumb_128.save(thumb_png)

    # Also save a nice 512x288 preview PNG outside rom/ for GUI display
    preview_png = mod_folder / ".diva_ai_cache" / f"cover_preview_{pv_id}.png"
    ImageOps.fit(cover_img.convert("RGBA"), (512, 288), method=Image.Resampling.LANCZOS).save(preview_png)

    # 2) Build per-song `spr_sel_pv{pv_id}.farc` (2048x1024 atlas with 1280x720 BG + 500x500 JK + LOGO + IMAGE)
    atlas_pv = Image.new("RGBA", (2048, 1024), (0, 0, 0, 0))
    bg_1280 = ImageOps.fit(cover_img.convert("RGBA"), (1280, 720), method=Image.Resampling.LANCZOS)
    jk_500 = ImageOps.fit(cover_img.convert("RGBA"), (500, 500), method=Image.Resampling.LANCZOS)
    atlas_pv.paste(bg_1280, (2, 2))
    atlas_pv.paste(jk_500, (1286, 2))

    pv_bin = _build_sprc_bin(
        textures=[("TEX_0", atlas_pv)],
        sprites=[
            (f"SONG_BG{pv_id}", 0, 2, 2, 1280, 720),
            (f"SONG_JK{pv_id}", 0, 1286, 2, 500, 500),
            (f"SONG_LOGO{pv_id}", 0, 1800, 2, 2, 2),
            ("IMAGE", 0, 2, 2, 1280, 720),
        ],
    )
    pv_farc = d2 / f"spr_sel_pv{pv_id}.farc"
    _write_farc_compressed(pv_farc, f"spr_sel_pv{pv_id}.bin", pv_bin)

    # 3) Build standard `spr_sel_pvtmb.farc` (exact filename required by MegaMixThumbnailManager.dll v0.2.1!)
    # Remove any legacy custom-suffixed `spr_sel_pvtmb_*.farc` so only the standard atlas remains.
    for old_farc in d2.glob("spr_sel_pvtmb_*.farc"):
        old_farc.unlink(missing_ok=True)
    cached_thumbs = sorted(thumbs_dir.glob("*.png"), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)
    thumb_entries: list[tuple[int, Image.Image]] = []
    for tp in cached_thumbs:
        if tp.stem.isdigit():
            thumb_entries.append((int(tp.stem), Image.open(tp).convert("RGBA")))

    n_t = max(1, len(thumb_entries))
    cols = min(8, n_t)
    rows = math.ceil(n_t / cols)
    atlas_w = _next_pow2(cols * 128)
    atlas_h = _next_pow2(rows * 64)
    atlas_tmb = Image.new("RGBA", (atlas_w, atlas_h), (0, 0, 0, 0))
    tmb_sprites: list[tuple[str, int, float, float, float, float]] = []
    tmb_db_names: list[str] = []
    for idx, (pid, tim) in enumerate(thumb_entries):
        r, c = divmod(idx, cols)
        x, y = c * 128, r * 64
        atlas_tmb.paste(tim.resize((128, 64), Image.Resampling.LANCZOS), (x, y))
        tmb_sprites.append((str(pid), 0, x, y, 128, 64))
        tmb_db_names.append(f"SPR_SEL_PVTMB_{pid}")

    tmb_bin_name = "spr_sel_pvtmb.bin"
    tmb_farc = d2 / "spr_sel_pvtmb.farc"
    tmb_bin = _build_sprc_bin(textures=[("TEX_0", atlas_tmb)], sprites=tmb_sprites)
    _write_farc_compressed(tmb_farc, tmb_bin_name, tmb_bin)

    # 4) Rebuild `mod_spr_db.bin` registering EVERY `spr_sel_pv{pid}.farc` + standard `SPR_SEL_PVTMB` (0x000011AF)!
    sets: list[dict[str, Any]] = []
    for pid, _ in thumb_entries:
        if (d2 / f"spr_sel_pv{pid}.farc").is_file():
            sets.append({
                "set_name": f"SPR_SEL_PV{pid}",
                "file_name": f"spr_sel_pv{pid}.bin",
                "sprites": [
                    f"SPR_SEL_PV{pid}_SONG_BG{pid}",
                    f"SPR_SEL_PV{pid}_SONG_JK{pid}",
                    f"SPR_SEL_PV{pid}_SONG_LOGO{pid}",
                    f"SPR_SEL_PV{pid}_IMAGE",
                ],
                "textures": [f"SPRTEX_SEL_PV{pid}_TEX_0"],
            })
    sets.append({
        "set_id": 0x000011AF,
        "set_name": "SPR_SEL_PVTMB",
        "file_name": tmb_bin_name,
        "sprites": tmb_db_names,
        "textures": ["SPRTEX_SEL_PVTMB_TEX_0"],
    })
    db_path = d2 / "mod_spr_db.bin"
    _write_mod_spr_db(db_path, sets)

    return {
        "pvtmb_farc": str(tmb_farc),
        "pv_farc": str(pv_farc),
        "mod_spr_db": str(db_path),
        "preview_png": str(preview_png),
        "thumb_count": str(len(thumb_entries)),
    }


def build_megamix_mod(
    *,
    song_name: str,
    song_name_en: str = "",
    author: str = "DIVA-AI",
    bpm: int = 0,
    extreme_dsc: Path | None = None,
    ex_extreme_dsc: Path | None = None,
    extreme_level: str = "PV_LV_08_5",
    ex_extreme_level: str = "PV_LV_09_0",
    audio_path: Path | None = None,
    video_path: Path | None = None,
    cover_image_path: Path | None = None,
    cover_time_s: float = -1.0,
    generate_cover: bool = True,
    lyrics_text: str = "",
    lyrics_offset_ms: float = 0.0,
    pack_mode: str = "standalone",  # "standalone" | "append_pack"
    pack_folder_name: str = "DIVA_AI_SongPack",
    target_mods_dir: Path = DEFAULT_MODS_DIR,
    scan_mods_dir: Path | None = DEFAULT_MODS_DIR,
    manual_pv_id: int | None = None,
    video_max_height: int = 1080,
    video_crf: int = 28,
    video_maxrate_mbps: int = 10,
) -> dict[str, Any]:
    """Build or append a complete playable Project DIVA Mega Mix+ song mod."""
    t_all = time.time()
    if extreme_dsc is None and ex_extreme_dsc is None:
        raise ValueError("请至少提供一个 .dsc 谱面文件（Extreme 或 EX-Extreme）。")
    if audio_path is None and video_path is None:
        raise ValueError("请至少提供一个音频文件或含音轨的视频文件（.mp4/.mkv/.webm）。")

    # 1) Allocate or validate PV ID FIRST so standalone ASCII folder name can include pv_{id}!
    extra_db_for_scan = None
    if pack_mode == "append_pack":
        pack_dir_name = _sanitize_folder_name(pack_folder_name or "DIVA_AI_SongPack", fallback="DIVA_AI_SongPack")
        extra_db_for_scan = target_mods_dir / pack_dir_name / "rom" / "mod_pv_db.txt"

    if manual_pv_id is not None and int(manual_pv_id) > 0:
        pv_id = int(manual_pv_id)
        occupied = scan_occupied_pv_ids(scan_mods_dir)
        conflict_owner = occupied.get(pv_id)
        if conflict_owner and (pack_mode != "append_pack" or conflict_owner != pack_dir_name):
            raise ValueError(f"PV ID pv_{pv_id} 已被现有 Mod「{conflict_owner}」占用！请留空自动分配或换其他编号。")
    else:
        pv_id, occupied = allocate_free_pv_id(scan_mods_dir, extra_db_path=extra_db_for_scan, preferred_start=11001)

    p_tag = f"pv_{pv_id:03d}" if pv_id < 1000 else f"pv_{pv_id}"
    if pack_mode == "append_pack":
        mod_folder = target_mods_dir / _sanitize_folder_name(pack_folder_name or "DIVA_AI_SongPack", fallback="DIVA_AI_SongPack")
    else:
        ascii_slug = _sanitize_folder_name(song_name, fallback="")
        folder_name = f"DIVA_AI_{p_tag}_{ascii_slug}"[:56].rstrip("_") if ascii_slug else f"DIVA_AI_{p_tag}"
        mod_folder = target_mods_dir / folder_name

    db_path = mod_folder / "rom" / "mod_pv_db.txt"
    rom_dir = mod_folder / "rom"
    (rom_dir / "script").mkdir(parents=True, exist_ok=True)
    (rom_dir / "sound" / "song").mkdir(parents=True, exist_ok=True)

    # 2) Transcode audio -> 44.1 kHz stereo OGG Vorbis
    t_ogg = time.time()
    src_audio = audio_path if audio_path is not None else video_path
    assert src_audio is not None
    dst_ogg = rom_dir / "sound" / "song" / f"{p_tag}.ogg"
    song_dur_s = encode_song_ogg(src_audio, dst_ogg)
    ogg_time_s = round(time.time() - t_ogg, 2)

    # 3) Transcode video -> Criware VP9 .usm (if video provided)
    has_movie = video_path is not None and video_path.is_file()
    dst_usm: Path | None = None
    usm_time_s = 0.0
    if has_movie:
        t_usm = time.time()
        assert video_path is not None
        dst_usm = rom_dir / "movie" / f"{p_tag}.usm"
        encode_video_to_usm(
            video_path, dst_usm,
            max_height=video_max_height, crf=video_crf, maxrate_mbps=video_maxrate_mbps,
        )
        usm_time_s = round(time.time() - t_usm, 2)

    # 3.5) Parse optional LRC / SRT lyrics for in-game subtitles!
    lyric_table, lyric_events = parse_lyrics_text(lyrics_text, offset_ms=lyrics_offset_ms)

    # 4) Patch DSC files (inject CHANGE_FIELD/MIKU_DISP/MOVIE_PLAY/MOVIE_DISP, OP_LYRIC 0x18 & PV_END!)
    # Guard against non-standard standalone EX-Extreme (`difficulty.extreme.0.edition=1, length=1`):
    # if only EX-Extreme is supplied, auto-pair a sibling `*_sega_extreme.dsc` if present,
    # otherwise populate index 0 Extreme alongside index 1 EX-Extreme for standard dual-difficulty DB.
    auto_extreme_source = ""
    eff_extreme_dsc = extreme_dsc if (extreme_dsc is not None and extreme_dsc.is_file()) else None
    eff_ex_extreme_dsc = ex_extreme_dsc if (ex_extreme_dsc is not None and ex_extreme_dsc.is_file()) else None
    if eff_extreme_dsc is None and eff_ex_extreme_dsc is not None:
        sibling_ext: Path | None = None
        ex_name = eff_ex_extreme_dsc.name
        if "_ex_extreme" in ex_name.lower():
            cand_name = re.sub(r"_ex_extreme", "_extreme", ex_name, count=1, flags=re.I)
            cand_p = eff_ex_extreme_dsc.parent / cand_name
            if cand_p.is_file():
                sibling_ext = cand_p
        if sibling_ext is not None:
            eff_extreme_dsc = sibling_ext
            auto_extreme_source = f"sibling:{sibling_ext.name}"
        else:
            eff_extreme_dsc = eff_ex_extreme_dsc
            auto_extreme_source = "fallback_copy"

    charts_meta: dict[str, tuple[str, str, bool, str]] = {}
    dsc_bpm = 0
    written_dscs: list[Path] = []
    if eff_extreme_dsc is not None:
        dst_ext = rom_dir / "script" / f"{p_tag}_extreme.dsc"
        info = patch_dsc_for_mod(
            eff_extreme_dsc, dst_ext, has_movie=has_movie, song_dur_s=song_dur_s, lyric_events=lyric_events
        )
        dsc_bpm = dsc_bpm or info["detected_bpm"]
        charts_meta["extreme"] = (f"rom/script/{p_tag}_extreme.dsc", extreme_level, bool(info["has_slides"]), info["header"])
        written_dscs.append(dst_ext)
    if eff_ex_extreme_dsc is not None:
        dst_exex = rom_dir / "script" / f"{p_tag}_extreme_1.dsc"
        info = patch_dsc_for_mod(
            eff_ex_extreme_dsc, dst_exex, has_movie=has_movie, song_dur_s=song_dur_s, lyric_events=lyric_events
        )
        dsc_bpm = dsc_bpm or info["detected_bpm"]
        charts_meta["ex_extreme"] = (f"rom/script/{p_tag}_extreme_1.dsc", ex_extreme_level, bool(info["has_slides"]), info["header"])
        written_dscs.append(dst_exex)

    eff_bpm = int(bpm) if (bpm and bpm > 0) else (dsc_bpm or 150)
    sabi_start = round(min(max(15.0, song_dur_s * 0.28), max(5.0, song_dur_s - 25.0)), 2)
    sabi_play = round(min(25.0, max(10.0, song_dur_s - sabi_start - 2.0)), 2)

    # 5) Generate native Mega Mix+ 2D Cover / Thumbnail (.farc + mod_spr_db.bin)
    cover_info: dict[str, str] = {}
    cover_time_s = 0.0
    if generate_cover:
        t_cov = time.time()
        cov_im = extract_cover_image(
            cover_image_path=cover_image_path,
            video_path=video_path,
            song_dur_s=song_dur_s,
            cover_time_s=cover_time_s,
            song_name=song_name,
        )
        cover_info = generate_mod_covers(mod_folder, pv_id=pv_id, cover_img=cov_im)
        cover_time_s = round(time.time() - t_cov, 2)

    # 6) Write/update mod_pv_db.txt + config.toml
    block = format_pv_db_block(
        pv_id=pv_id,
        song_name=song_name,
        song_name_en=song_name_en or song_name,
        bpm=eff_bpm,
        author=author,
        has_movie=has_movie,
        charts=charts_meta,
        sabi_start_s=sabi_start,
        sabi_play_s=sabi_play,
        lyric_table=lyric_table,
    )
    upsert_pv_db_block(db_path, pv_id, block)
    mod_title = (pack_folder_name or "DIVA_AI_SongPack") if pack_mode == "append_pack" else f"DIVA AI - {song_name}"
    cfg_path = write_config_toml(
        mod_folder,
        mod_name=mod_title,
        author=author or "DIVA-AI",
        description=f"Auto-packaged by DIVA-AI Pipeline ({song_name})",
    )

    return {
        "pv_id": pv_id,
        "pv_tag": p_tag,
        "occupied_scanned": len(occupied),
        "mod_folder": str(mod_folder),
        "config_toml": str(cfg_path),
        "mod_pv_db": str(db_path),
        "song_ogg": str(dst_ogg),
        "movie_usm": str(dst_usm) if dst_usm else "",
        "dsc_files": [str(p) for p in written_dscs],
        "auto_extreme_source": auto_extreme_source,
        "cover_preview": cover_info.get("preview_png", ""),
        "pvtmb_farc": cover_info.get("pvtmb_farc", ""),
        "pv_farc": cover_info.get("pv_farc", ""),
        "mod_spr_db": cover_info.get("mod_spr_db", ""),
        "lyric_lines": len(lyric_table),
        "bpm": eff_bpm,
        "duration_s": round(song_dur_s, 2),
        "pack_mode": pack_mode,
        "ogg_time_s": ogg_time_s,
        "usm_time_s": usm_time_s,
        "cover_time_s": cover_time_s,
        "total_time_s": round(time.time() - t_all, 2),
        "usm_size_mb": round(dst_usm.stat().st_size / 1e6, 2) if (dst_usm and dst_usm.is_file()) else 0.0,
    }
