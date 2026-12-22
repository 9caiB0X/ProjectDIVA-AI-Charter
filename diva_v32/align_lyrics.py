"""AI Forced Lyric Alignment (Plain-Text Lyrics + Audio/Vocals -> Synced .lrc).

Uses `stable-ts` (Whisper cross-attention DTW forced alignment) on clean separated vocals
(reusing cached BS-Roformer or Off-Vocal stems whenever available) to align exact ground-truth
Japanese / Chinese / English / Korean lyric lines without altering a single character.

Usage:
    python diva_v32/align_lyrics.py "song.mp4" --lyrics-file "lyrics.txt" --out-lrc "out.lrc"
    python diva_v32/align_lyrics.py "song.mp4" --vocal-path "vocals.ogg" --lyrics-file "lyrics.txt" --out-lrc "out.lrc"
"""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, ROOT_DIR):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from infer_diva_rhythm import V32_SR, decode_audio_16k_raw, ensure_vocal_stem_16k

# Header / metadata lines that are never sung (e.g. "曲名 『...』", "作詞 ...", "作曲 ...", "[Chorus]")
META_LINE_PAT = re.compile(
    r"^(?:"
    r"(?:曲名|歌名|标题|標題|タイトル|作[词詞]|作曲|[编編]曲|演唱|歌手|歌|原唱|翻唱|调教|調教|混音|词曲|詞曲|"
    r"Vocal|Vocals|Music|Lyrics|Lyric|Arrange|Arrangement|Composer|Mix|Mastering|Illust|Movie|BPM|Off[\s_-]*Vocal)"
    r"\s*(?:[:：]|[\s　]+)"
    r"|\[(?:Intro|Verse|Pre-?Chorus|Chorus|Bridge|Outro|Interlude|Solo|Hook|Aメロ|Bメロ|サビ|間奏|前奏|副歌|主歌)[^\]]*\]"
    r"|[-=_~—─＝]{3,}"
    r")",
    flags=re.IGNORECASE,
)


def read_text_auto_encoding(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "gb18030", "shift_jis", "utf-16"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def clean_plain_lyrics(raw_text: str) -> tuple[list[str], list[str]]:
    """Return (sung_lines, skipped_meta_lines) preserving exact original text of every sung line."""
    text = (raw_text or "").replace("\r\n", "\n").replace("\r", "\n")
    sung: list[str] = []
    skipped: list[str] = []
    # Strip existing LRC/SRT tags if someone accidentally passes partially tagged text
    lrc_tag = re.compile(r"\[\d{1,3}:\d{2}(?:[.:]\d{1,3})?\]")
    for raw_ln in text.split("\n"):
        ln = lrc_tag.sub("", raw_ln).strip()
        if not ln:
            continue
        if META_LINE_PAT.match(ln):
            skipped.append(ln)
            continue
        sung.append(ln)
    return sung, skipped


def detect_lyrics_language(lines: list[str]) -> str:
    joined = "".join(lines)
    n_kana = sum(1 for ch in joined if ("\u3040" <= ch <= "\u30ff") or ("\uff66" <= ch <= "\uff9f"))
    n_hangul = sum(1 for ch in joined if "\uac00" <= ch <= "\ud7af")
    n_cjk = sum(1 for ch in joined if "\u4e00" <= ch <= "\u9fff")
    n_latin = sum(1 for ch in joined if ("a" <= ch.lower() <= "z"))
    if n_kana >= max(4, int(0.05 * max(1, len(joined)))):
        return "ja"
    if n_hangul >= max(4, int(0.05 * max(1, len(joined)))):
        return "ko"
    if n_cjk >= max(4, n_latin):
        return "zh"
    return "en"


def format_lrc_ts(ms: int) -> str:
    ms = max(0, int(round(ms)))
    mm = ms // 60000
    ss = (ms % 60000) // 1000
    cs = (ms % 1000) // 10
    return f"[{mm:02d}:{ss:02d}.{cs:02d}]"


def align_plain_lyrics_to_lrc(
    audio_path: Path,
    raw_lyrics: str,
    *,
    vocal_path: Path | None = None,
    model_size: str = "small",
    language: str = "auto",
    offset_ms: float = 0.0,
    separate_vocals: bool = True,
    cache_dir: Path | None = None,
) -> tuple[str, dict]:
    """Run Whisper forced alignment via stable-ts and return (lrc_text, summary_dict)."""
    import stable_whisper

    t0 = time.time()
    sung_lines, skipped_meta = clean_plain_lyrics(raw_lyrics)
    if not sung_lines:
        raise ValueError("歌词文本为空（或全部被识别为曲名/作者信息行），请检查输入的歌词内容。")

    eff_lang = detect_lyrics_language(sung_lines) if (not language or language == "auto") else language
    print(f"[LyricAlign] Lines={len(sung_lines)} (skipped {len(skipped_meta)} header lines) | lang={eff_lang} | model={model_size}")
    if skipped_meta:
        print(f"[LyricAlign] Skipped headers: {' | '.join(skipped_meta[:6])}")

    # 1) Obtain clean 16 kHz vocal audio for maximum singing alignment accuracy
    eff_audio = vocal_path if (vocal_path is not None and vocal_path.is_file()) else None
    audio_source = "custom_vocal"
    if eff_audio is None:
        if separate_vocals:
            cdir = cache_dir or (ROOT_DIR / "gui_output" / ".lyrics_cache")
            cdir.mkdir(parents=True, exist_ok=True)
            sig = hashlib.md5(f"{audio_path.name}:{audio_path.stat().st_size}".encode("utf-8", errors="ignore")).hexdigest()[:10]
            cache_ogg = cdir / f"voc_{sig}_16k.ogg"
            eff_audio = ensure_vocal_stem_16k(audio_path, cache_ogg)
            audio_source = "bs_roformer_vocal"
        else:
            eff_audio = audio_path
            audio_source = "raw_mix"

    y_16k = decode_audio_16k_raw(eff_audio)
    if len(y_16k) < V32_SR:
        raise RuntimeError(f"音频过短，无法对齐：{eff_audio}")
    dur_s = len(y_16k) / float(V32_SR)
    print(f"[LyricAlign] Loaded {audio_source}: {eff_audio.name} ({dur_s:.1f}s)")

    # 2) Run stable-ts forced alignment strictly preserving original line splits
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_load = time.time()
    model = stable_whisper.load_model(model_size, device=device)
    print(f"[LyricAlign] Loaded Whisper '{model_size}' on {device} in {time.time() - t_load:.1f}s")

    t_al = time.time()
    joined_text = "\n".join(sung_lines)
    result = model.align(
        y_16k,
        joined_text,
        language=eff_lang,
        original_split=True,
        regroup=False,
        fast_mode=False,
        suppress_silence=True,
        vad=False,
        verbose=None,
    )
    print(f"[LyricAlign] Forced alignment finished in {time.time() - t_al:.1f}s (segments={len(result.segments)})")

    # 3) Map aligned segments back 1-to-1 to exact original lyric lines + clean interlude clears
    segs = list(result.segments)
    aligned_rows: list[tuple[int, int, str]] = []
    if len(segs) == len(sung_lines):
        for seg, orig_ln in zip(segs, sung_lines):
            st_ms = max(0, int(round(float(seg.start) * 1000.0 + offset_ms)))
            ed_ms = max(st_ms + 250, int(round(float(seg.end) * 1000.0 + offset_ms)))
            aligned_rows.append((st_ms, ed_ms, orig_ln))
    else:
        # Fallback if stable-ts merged/split any edge line: use segment texts directly
        for seg in segs:
            txt = (seg.text or "").strip()
            if not txt:
                continue
            st_ms = max(0, int(round(float(seg.start) * 1000.0 + offset_ms)))
            ed_ms = max(st_ms + 250, int(round(float(seg.end) * 1000.0 + offset_ms)))
            aligned_rows.append((st_ms, ed_ms, txt))

    if not aligned_rows:
        raise RuntimeError("AI 对齐未生成有效歌词时间戳，请检查音频与歌词是否匹配。")

    # Enforce strict monotonicity and insert clear tags on long interludes (using vocal RMS end detection)
    rms_hop = int(0.05 * V32_SR)  # 50 ms frame
    n_rms = max(1, len(y_16k) // rms_hop)
    frame_rms = np.sqrt(
        np.mean(y_16k[: n_rms * rms_hop].reshape(n_rms, rms_hop) ** 2, axis=1) + 1e-12
    )
    active_ref = float(np.percentile(frame_rms, 90)) if len(frame_rms) else 0.0
    silence_thr = 0.08 * active_ref

    lrc_lines: list[str] = []
    last_ts = -1000
    for i, (st_ms, ed_ms, txt) in enumerate(aligned_rows):
        if st_ms <= last_ts:
            st_ms = last_ts + 80
        lrc_lines.append(f"{format_lrc_ts(st_ms)}{txt}")
        last_ts = st_ms
        next_st = aligned_rows[i + 1][0] if (i + 1) < len(aligned_rows) else int(dur_s * 1000)

        # Refine vocal end inside [st_ms, next_st] when there is a big interlude gap (>= 5.5s)
        eff_ed = ed_ms
        if (next_st - st_ms) >= 5500 and silence_thr > 1e-5:
            f_lo = max(0, int(st_ms / 50))
            f_hi = min(len(frame_rms), int((next_st - 300) / 50))
            if f_hi > f_lo + 10:
                seg_rms = frame_rms[f_lo:f_hi]
                # Find first sustained silence (>= 1.2s = 24 frames) after at least 1.0s of singing
                run_silent = 0
                for k in range(min(20, len(seg_rms)), len(seg_rms)):
                    if seg_rms[k] < silence_thr:
                        run_silent += 1
                        if run_silent >= 24:
                            eff_ed = min(eff_ed, int((f_lo + k - 24) * 50))
                            break
                    else:
                        run_silent = 0

        clear_ms = max(st_ms + 300, min(eff_ed + 350, next_st - 150))
        if (i + 1) < len(aligned_rows) and (next_st - eff_ed) >= 3500 and clear_ms > last_ts:
            lrc_lines.append(format_lrc_ts(clear_ms))
            last_ts = clear_ms
        elif (i + 1) == len(aligned_rows):
            end_clear = min(int(dur_s * 1000), max(st_ms + 600, eff_ed + 500))
            if end_clear > last_ts:
                lrc_lines.append(format_lrc_ts(end_clear))
                last_ts = end_clear

    lrc_text = "\n".join(lrc_lines) + "\n"
    summary = {
        "language": eff_lang,
        "model": model_size,
        "audio_source": audio_source,
        "duration_s": round(dur_s, 2),
        "input_lines": len(sung_lines),
        "skipped_headers": len(skipped_meta),
        "aligned_lines": len(aligned_rows),
        "first_ms": aligned_rows[0][0],
        "last_ms": aligned_rows[-1][0],
        "total_time_s": round(time.time() - t0, 2),
    }
    return lrc_text, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Align plain-text lyrics to audio and output synced .lrc.")
    parser.add_argument("audio", type=Path, help="Song audio or MV video file")
    parser.add_argument("--lyrics-file", type=Path, required=True, help="Plain-text lyrics file")
    parser.add_argument("--out-lrc", type=Path, required=True, help="Destination .lrc file")
    parser.add_argument("--vocal-path", type=Path, default=None, help="Optional pre-separated clean vocal stem")
    parser.add_argument("--model", choices=["base", "small", "medium", "large-v3-turbo"], default="small")
    parser.add_argument("--language", default="auto", help="auto | ja | zh | en | ko")
    parser.add_argument("--offset-ms", type=float, default=0.0)
    parser.add_argument("--no-separate", action="store_true", help="Skip BS-Roformer and align directly on audio")
    args = parser.parse_args()

    raw_lyrics = read_text_auto_encoding(args.lyrics_file.resolve())
    lrc_text, summary = align_plain_lyrics_to_lrc(
        args.audio.resolve(),
        raw_lyrics,
        vocal_path=args.vocal_path.resolve() if args.vocal_path else None,
        model_size=args.model,
        language=args.language,
        offset_ms=float(args.offset_ms),
        separate_vocals=not bool(args.no_separate),
    )
    args.out_lrc.parent.mkdir(parents=True, exist_ok=True)
    args.out_lrc.write_text(lrc_text, encoding="utf-8")
    print(f"[LyricAlign] Saved {summary['aligned_lines']} lines -> {args.out_lrc} ({summary['total_time_s']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
