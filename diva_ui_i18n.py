"""Bilingual (Chinese / English) UI text & option-mapping helpers for ProjectDIVA-AI-Charter."""

from __future__ import annotations

import os
from typing import Any

LANG_ZH = "中文"
LANG_EN = "English"


def get_default_lang() -> str:
    env_lang = os.environ.get("DIVA_UI_LANG", "").strip().lower()
    if env_lang in ("en", "english", "en_us", "en-us"):
        return LANG_EN
    return LANG_ZH


DEFAULT_LANG = get_default_lang()

# Canonical internal mode constants (keep original ZH strings for 100% backwards compatibility)
MODE_DIVA_SEGA = "DIVA-AI 专属二阶段制谱（双轨人声采音 + SEGA官方T0排键，最新默认推荐）"
MODE_MAPPERATORINATOR = "Mapperatorinator V32 原版直出（备选）"
MODE_SOME_MIDI = "BS-Roformer + SOME 歌声转MIDI直出（纯人声旋律路线）"
MODE_SEPARATE_ONLY = "仅人声分离与伴奏提取（BS-Roformer + FFmpeg）"

# Choice tables: (zh_label, en_label, internal_value)
AUDIO_MODE_PAIRS: list[tuple[str, str, str]] = [
    (
        MODE_DIVA_SEGA,
        "DIVA-AI 2-Stage Charter (Dual-Stem Rhythm + Official SEGA T0 Layout, Recommended)",
        MODE_DIVA_SEGA,
    ),
    (
        MODE_MAPPERATORINATOR,
        "Mapperatorinator V32 Direct (Legacy Fallback)",
        MODE_MAPPERATORINATOR,
    ),
    (
        MODE_SOME_MIDI,
        "BS-Roformer + SOME Vocal-to-MIDI (Vocal Melody Pipeline)",
        MODE_SOME_MIDI,
    ),
    (
        MODE_SEPARATE_ONLY,
        "Vocal & Instrumental Separation Only (BS-Roformer + FFmpeg)",
        MODE_SEPARATE_ONLY,
    ),
]

DIVA_RHYTHM_PAIRS: list[tuple[str, str, str]] = [
    (
        "全能高速版 v2_final（推荐，兼顾200BPM快歌与1/16连打）",
        "All-Round Fast v2_final (Recommended — handles 200 BPM & 1/16 streams)",
        "rhythm_dual_v2_final",
    ),
    (
        "经典官方精修 v2_t0ft（适合中慢速传统SEGA曲风）",
        "Classic Official T0-FT v2_t0ft (Optional zip — classic mid-tempo SEGA style)",
        "rhythm_dual_v2_t0ft",
    ),
]

DIVA_SLIDE_PAIRS: list[tuple[str, str, tuple[str, str]]] = [
    (
        "经典无滑键（Extreme，最稳纯按键+多押+长条，推荐）",
        "Classic No-Slide (Extreme — buttons + chords + holds, Recommended)",
        ("extreme", "off"),
    ),
    (
        "官方点缀滑键+链滑（EX-Extreme，含type=15/16链滑）",
        "Official Slides & Chain-Slides (EX-Extreme — standard type=15/16)",
        ("ex_extreme", "sega"),
    ),
]

DIVA_SENSITIVITY_PAIRS: list[tuple[str, str, tuple[int, int, int]]] = [
    (
        "均衡（人声 2/5 票 + 纯伴奏 3/5 票，更干净）",
        "Balanced (Vocal 2/5 + Inst 3/5 consensus, cleaner)",
        (5, 2, 3),
    ),
    (
        "防漏音 / 高召回（全曲 2/7 票，补回边缘轻音，推荐修谱党）",
        "High Recall / Anti-Miss (2/7 consensus everywhere, captures soft notes)",
        (7, 2, 2),
    ),
]

DIVA_STEM_PAIRS: list[tuple[str, str, str]] = [
    (
        "自动（默认：原曲自动分人声；若下方拖入辅助轨则自动启用）",
        "Auto (Default: auto BS-Roformer; auto-uses custom stems if provided below)",
        "auto",
    ),
    (
        "原曲 + 官方纯伴奏辅助（自动对齐抵消抠人声，推荐 V家 Off-Vocal）",
        "Mix + Official Off-Vocal (Auto-aligned phase/STFT cancellation)",
        "mix_plus_inst",
    ),
    (
        "原曲 + 手动人声 / 纯人声 + 纯伴奏双轨辅助（跳过分离，最高精度）",
        "Custom Vocal + Instrumental Pair (Skip separation, highest accuracy)",
        "custom_pair",
    ),
    (
        "单人声模式（只喂纯人声，纯跟人声采音）",
        "Vocal-Only Mode (Chart strictly from vocal stem)",
        "vocal_only",
    ),
    (
        "单无人声模式（只喂纯伴奏，纯采伴奏乐器）",
        "Instrumental-Only Mode (Chart strictly from instrumental stem)",
        "inst_only",
    ),
]

MAPPER_MODE_PAIRS: list[tuple[str, str, int]] = [
    ("osu!taiko 太鼓模式（单轨咚咔，最贴合歌姬计划，推荐）", "osu!taiko (Single-track rhythm, best for DIVA)", 1),
    ("osu!standard 戳泡泡模式（自带 2D 屏幕轨迹）", "osu!standard (Includes 2D cursor trajectories)", 0),
    ("osu!mania 4K 模式", "osu!mania 4K", 3),
]

LYRIC_LANG_PAIRS: list[tuple[str, str, str]] = [
    ("自动识别（推荐）", "Auto Detect (Recommended)", "auto"),
    ("日语 (ja)", "Japanese (ja)", "ja"),
    ("中文 (zh)", "Chinese (zh)", "zh"),
    ("英语 (en)", "English (en)", "en"),
    ("韩语 (ko)", "Korean (ko)", "ko"),
]

LYRIC_MODEL_PAIRS: list[tuple[str, str, str]] = [
    ("small（极速 ~5秒，推荐）", "small (Fast ~5s, Recommended)", "small"),
    ("medium（高精度，首次需下载 1.5GB）", "medium (High accuracy, 1.5 GB first download)", "medium"),
]

MOD_PACK_PAIRS: list[tuple[str, str, str]] = [
    (
        "独立单曲 Mod 文件夹（一首歌一个 Mod，最清爽）",
        "Standalone Single-Song Mod Folder (Cleanest, 1 song per mod)",
        "standalone",
    ),
    (
        "追加到自制曲合集 Mod（多首歌合并进同一个 Mod，自动追加 mod_pv_db）",
        "Append to Custom Song Pack Mod (Merges multiple songs into one mod)",
        "append_pack",
    ),
]

MOD_RES_PAIRS: list[tuple[str, str, int]] = [
    ("1080p（清晰，推荐）", "1080p (Crisp, Recommended)", 1080),
    ("720p（转码更快、体积更小）", "720p (Faster encode, smaller file)", 720),
]

MOD_BITRATE_PAIRS: list[tuple[str, str, int]] = [
    ("10 Mbps 封顶（画质零损、体积均衡，推荐）", "10 Mbps Cap (Balanced quality & size, Recommended)", 10),
    ("6 Mbps 封顶（体积更小、加载更快）", "6 Mbps Cap (Smaller file, faster load)", 6),
    ("不封顶（原生码率，高动态 MV 体积可能偏大）", "Uncapped (Native bitrate, may produce large USM)", 0),
]


def choices_for(pairs: list[tuple[str, str, Any]], lang: str) -> list[str]:
    idx = 1 if lang == LANG_EN else 0
    return [p[idx] for p in pairs]


def build_bilingual_map(pairs: list[tuple[str, str, Any]], value_fn=None) -> dict[str, Any]:
    """Return a dict containing ZH keys first (preserving default iteration order), followed by EN keys."""
    out: dict[str, Any] = {}
    for zh, _en, val in pairs:
        out[zh] = value_fn(val) if value_fn else val
    for _zh, en, val in pairs:
        out[en] = value_fn(val) if value_fn else val
    return out


def translate_choice(current_label: str | None, pairs: list[tuple[str, str, Any]], target_lang: str) -> str:
    """Translate the currently selected dropdown/radio label to target_lang while preserving the selection."""
    idx = 1 if target_lang == LANG_EN else 0
    if current_label:
        for zh, en, _ in pairs:
            if current_label == zh or current_label == en:
                return pairs[pairs.index((zh, en, _))][idx]
    return pairs[0][idx]


def resolve_audio_mode(label: str | None) -> str:
    for zh, en, val in AUDIO_MODE_PAIRS:
        if label == zh or label == en:
            return val
    return MODE_DIVA_SEGA


HERO_HTML = {
    LANG_ZH: """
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
""",
    LANG_EN: """
<div class="diva-hero">
  <div class="diva-hero-top">
    <div>
      <h1 class="diva-title">Project DIVA Mega Mix+ AI Auto-Charter &amp; Mod Builder</h1>
      <p class="diva-sub">
        Drop any song audio or MV to generate playable <b>.dsc</b> charts &amp; Mega Mix+ Mods ——
        Stage-1 <b>BS-Roformer Dual-Stem Autoregressive Rhythm</b> locks beat timestamps, and Stage-2 <b>Official SEGA T0 Layout Model</b> generates button colors, chords, holds, slides, and 2D trajectories.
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
      ✦ Author: KuRnTa · Bilibili
    </a>
    <span class="diva-badge">Stage-1 · 216M Dual-Stem Rhythm</span>
    <span class="diva-badge">Stage-2 · 294 Official SEGA T0 Layout</span>
    <span class="diva-badge">Anti-Miss 2/7 Consensus</span>
    <span class="diva-badge">One-Click Mega Mix+ Mod (.usm + .ogg + .dsc)</span>
  </div>
</div>
""",
}

FOOTER_HTML = {
    LANG_ZH: """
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
""",
    LANG_EN: """
<div class="diva-credit-footer">
  <div>
    Made by <b>KuRnTa</b> ｜ Project DIVA Mega Mix+ AI Auto-Charter &amp; Mod Builder
  </div>
  <div>
    Bilibili:
    <a href="https://space.bilibili.com/431800225" target="_blank" rel="noopener noreferrer">
      space.bilibili.com/431800225
    </a>
    &nbsp;·&nbsp; Free &amp; Open Source — Do Not Resell
  </div>
</div>
""",
}

# Component labels & placeholders keyed by component name
UI_LABELS: dict[str, dict[str, str]] = {
    # Tab 1 Left
    "drop_files": {
        LANG_ZH: "拖入原曲音频（.mp3 / .wav / .ogg / .flac / .mp4）或 .osu / .osz 谱面",
        LANG_EN: "Drop Song Audio / MV (.mp3 / .wav / .ogg / .flac / .mp4) or .osu / .osz Chart",
    },
    "audio_mode": {LANG_ZH: "引擎模式", LANG_EN: "Engine Mode"},
    "detected_box": {LANG_ZH: "队列识别状态", LANG_EN: "Queue Status"},
    "out_dir_box": {LANG_ZH: "输出保存目录", LANG_EN: "Output Directory"},
    "open_dir_btn": {LANG_ZH: "打开目录", LANG_EN: "Open Folder"},
    "run_btn": {LANG_ZH: "开始一键生成 DIVA .dsc 谱面", LANG_EN: "Generate DIVA .dsc Chart"},
    # Tab 1 Right (DIVA-AI)
    "diva_rhythm_label": {LANG_ZH: "一阶段采音底座", LANG_EN: "Stage-1 Rhythm Checkpoint"},
    "diva_sensitivity_label": {LANG_ZH: "采音灵敏度（防漏音开关）", LANG_EN: "Sensitivity (Anti-Miss Switch)"},
    "diva_slide_label": {LANG_ZH: "二阶段滑键模式", LANG_EN: "Stage-2 Slide Mode"},
    "diva_chord_bias": {
        LANG_ZH: "多押张力（0.0 偏轻 / 0.7 标准SEGA / 1.2 重多押）",
        LANG_EN: "Chord Bias (0.0 Light / 0.7 Standard SEGA / 1.2 Heavy Chords)",
    },
    "diva_slide_bias": {
        LANG_ZH: "滑键密度（仅滑键模式生效，越低越克制）",
        LANG_EN: "Slide Density (Slide mode only; lower = more restrained)",
    },
    "diva_reuse_stage1": {
        LANG_ZH: "复用上次采音（同曲调多押 / 开关滑键 / 换种子，15秒极速重排）",
        LANG_EN: "Reuse Stage-1 Beats (Fast ~15s re-layout for chords/slides/seed tweaks)",
    },
    "diva_auto_dual_diff": {
        LANG_ZH: "选 EX-Extreme 时顺手补出普通 Extreme（复用拍点 ~15s，标准双难度）",
        LANG_EN: "Auto-Generate Standard Extreme with EX-Extreme (~15s reuse, Standard Dual-Diff)",
    },
    "diva_seed": {LANG_ZH: "排键随机种子", LANG_EN: "Layout Seed"},
    "acc_stem": {
        LANG_ZH: "高级分轨辅助（可选：原曲+官方Off-Vocal抵消 / 单人声 / 单无人声 / 双轨，默认自动识别）",
        LANG_EN: "Advanced Stem Assist (Optional: Mix + Off-Vocal Cancellation / Custom Stems)",
    },
    "diva_stem_mode_label": {LANG_ZH: "分轨输入模式", LANG_EN: "Stem Input Mode"},
    "diva_custom_vocal_file": {
        LANG_ZH: "纯人声轨（可选，支持单人声模式或双轨辅助）",
        LANG_EN: "Isolated Vocal Stem (Optional — Vocal-Only or Custom Pair)",
    },
    "diva_custom_inst_file": {
        LANG_ZH: "纯伴奏 / 官方 Off-Vocal（可配左侧原曲自动对齐抠人声，或单独使用）",
        LANG_EN: "Instrumental / Official Off-Vocal (Auto-aligns with Mix or Inst-Only)",
    },
    "acc_tempo": {
        LANG_ZH: "节拍与飞速微调（默认留空全自动识别，一般不用改）",
        LANG_EN: "Tempo & Fly-In Timing Tweaks (Leave Blank for Auto)",
    },
    "manual_bpm_box": {LANG_ZH: "手动锁定 BPM", LANG_EN: "Manual BPM Lock"},
    "manual_bpm_ph": {LANG_ZH: "留空自动识别", LANG_EN: "Auto detect"},
    "global_offset_box": {LANG_ZH: "手动全局偏移 (ms)", LANG_EN: "Manual Global Offset (ms)"},
    "global_offset_ph": {LANG_ZH: "留空自动校准", LANG_EN: "Auto calibrate"},
    "flying_time_ms": {
        LANG_ZH: "飞入时间 TARGET_FLYING_TIME (ms，歌姬计划标准 1000)",
        LANG_EN: "TARGET_FLYING_TIME (ms — DIVA standard 1000)",
    },
    "export_json": {LANG_ZH: "同时导出 .json 统计", LANG_EN: "Export .json Summary"},
    "bpm_min_box": {LANG_ZH: "BPM 下限", LANG_EN: "Min BPM"},
    "bpm_max_box": {LANG_ZH: "BPM 上限", LANG_EN: "Max BPM"},
    "subdivision_box": {LANG_ZH: "分音精度", LANG_EN: "Subdivision"},
    "center_only": {LANG_ZH: "居中排布(仅旧模式)", LANG_EN: "Center Only (Legacy)"},
    # Tab 1 Legacy Toolbox
    "acc_mapper": {LANG_ZH: "Mapperatorinator V32 原版制谱参数", LANG_EN: "Mapperatorinator V32 Parameters"},
    "mapper_gamemode_label": {LANG_ZH: "生成模式", LANG_EN: "Gamemode"},
    "mapper_difficulty": {LANG_ZH: "目标星级难度", LANG_EN: "Target Star Rating"},
    "mapper_year": {LANG_ZH: "编谱年代风格", LANG_EN: "Mapping Year Style"},
    "mapper_super_timing": {LANG_ZH: "启用 Super Timing 20轮定拍", LANG_EN: "Enable Super Timing (20 rounds)"},
    "mapper_auto_align": {LANG_ZH: "自动补偿解码偏移", LANG_EN: "Auto Decode Offset Compensation"},
    "mapper_seed": {LANG_ZH: "随机种子", LANG_EN: "Random Seed"},
    "acc_some": {
        LANG_ZH: "SOME 歌声转MIDI / BS-Roformer 人声分离参数",
        LANG_EN: "SOME Vocal-to-MIDI / BS-Roformer Separation Options",
    },
    "sep_model": {LANG_ZH: "分离模型", LANG_EN: "Separator Model"},
    "gate_threshold": {LANG_ZH: "噪声门限", LANG_EN: "Noise Gate Threshold"},
    "enable_clean": {LANG_ZH: "FFmpeg 带通+Gate 清洗", LANG_EN: "FFmpeg Bandpass + Gate Clean"},
    "include_interludes": {LANG_ZH: "间奏补齐伴奏鼓点", LANG_EN: "Fill Interludes from Instrumental"},
    "melodic_layout": {LANG_ZH: "按音高排布位置", LANG_EN: "Pitch-Guided Layout"},
    "midi_quantize": {LANG_ZH: "1/16 锁拍", LANG_EN: "1/16 Snap"},
    "midi_alternate": {LANG_ZH: ">4连打交替", LANG_EN: "Alternate >4 Streams"},
    "min_vocal_note_ms": {LANG_ZH: "最短人声音符 (ms)", LANG_EN: "Min Vocal Note (ms)"},
    "interlude_delta": {LANG_ZH: "间奏灵敏度", LANG_EN: "Interlude Sensitivity"},
    "midi_min_hold": {LANG_ZH: "长条阈值 (ms)", LANG_EN: "Min Hold Duration (ms)"},
    "acc_osu": {LANG_ZH: "直接拖入 .osu / .osz 转换参数", LANG_EN: "Direct .osu / .osz Converter Options"},
    "diff_filter": {LANG_ZH: ".osz 难度筛选", LANG_EN: ".osz Difficulty Filter"},
    "diff_filter_ph": {LANG_ZH: "留空默认首份", LANG_EN: "Blank = first diff"},
    "convert_all_diffs": {LANG_ZH: "转换全部难度", LANG_EN: "Convert All Diffs"},
    "osu_auto_align": {LANG_ZH: "自动时移校准", LANG_EN: "Auto Time Align"},
    "osu_prune_ghosts": {LANG_ZH: "过滤空拍垫键", LANG_EN: "Prune Ghost Notes"},
    "no_chords": {LANG_ZH: "过滤多押", LANG_EN: "Remove Chords"},
    "alternate_streams": {LANG_ZH: "连打双键交替", LANG_EN: "Alternate Streams"},
    "quantize_box": {LANG_ZH: "1/16 吸附", LANG_EN: "1/16 Quantize"},
    "chord_window": {LANG_ZH: "多押窗口 (ms)", LANG_EN: "Chord Window (ms)"},
    "min_gap": {LANG_ZH: "碎音阈值 (0=自动)", LANG_EN: "Min Gap ms (0=Auto)"},
    "stream_threshold": {LANG_ZH: "连打阈值 (0=自动)", LANG_EN: "Stream Threshold ms (0=Auto)"},
    "min_hold": {LANG_ZH: "最短长条 (ms)", LANG_EN: "Min Hold (ms)"},
    # Tab 1 Bottom Output
    "status_log": {LANG_ZH: "运行日志与谱面结构统计", LANG_EN: "Run Log & Chart Statistics"},
    "output_files": {
        LANG_ZH: "产物下载（.dsc / timeline_preview.txt / chart_summary.json）",
        LANG_EN: "Download Outputs (.dsc / timeline_preview.txt / chart_summary.json)",
    },
    "vocals_audio": {LANG_ZH: "分离人声轨试听", LANG_EN: "Separated Vocals Preview"},
    "vocals_path_box": {LANG_ZH: "缓存人声路径", LANG_EN: "Cached Vocals Path"},
    # Tab 2 Mod Builder
    "load_latest_btn": {
        LANG_ZH: "载入刚才 AI 生成的最新谱面与素材",
        LANG_EN: "Load Latest AI-Generated Charts & Media",
    },
    "mod_video_file": {
        LANG_ZH: "拖入 MV 视频（.mp4/.mkv/.webm，自动转 .usm 并可抽音轨）",
        LANG_EN: "Drop MV Video (.mp4/.mkv/.webm — converts to .usm & extracts audio)",
    },
    "mod_audio_file": {
        LANG_ZH: "拖入独立音频（可选；留空自动抽视频音轨转 .ogg）",
        LANG_EN: "Drop Separate Audio (Optional; extracts from video if empty)",
    },
    "mod_ext_dsc_file": {
        LANG_ZH: "Extreme 谱面 (.dsc，推荐无滑键版)",
        LANG_EN: "Extreme Chart (.dsc, no-slide recommended)",
    },
    "mod_exex_dsc_file": {
        LANG_ZH: "EX-Extreme 谱面 (.dsc，可选滑键版)",
        LANG_EN: "EX-Extreme Chart (.dsc, optional slide version)",
    },
    "mod_cover_file": {
        LANG_ZH: "自定义封面图（可选 .png/.jpg；留空自动从 MV 截取高清帧生成选歌缩略图 + 曲绘背景）",
        LANG_EN: "Custom Cover Image (Optional .png/.jpg; auto-captures MV highlight frame if empty)",
    },
    "acc_lyrics": {
        LANG_ZH: "游玩歌词字幕（支持 LRC / SRT / 纯文本 AI 自动打轴，支持双语两行）",
        LANG_EN: "In-Game Lyrics Subtitles (LRC / SRT / Plain-Text AI Forced Alignment)",
    },
    "mod_lyrics_file": {
        LANG_ZH: "上传歌词文件（支持 .lrc / .srt，也支持无时间轴的纯文本 .txt）",
        LANG_EN: "Upload Lyrics File (.lrc / .srt or untimed plain-text .txt)",
    },
    "mod_lyrics_text": {
        LANG_ZH: "或直接粘贴歌词（LRC / SRT 或纯文本；点下方按钮可一键 AI 打轴并实时预览）",
        LANG_EN: "Or Paste Lyrics (LRC / SRT or plain text; click AI Align below to timestamp)",
    },
    "mod_lyrics_ph": {
        LANG_ZH: "[00:12.34]第一句歌词\n[00:16.80]第二句歌词\n（也可以直接粘贴无时间轴的纯文本歌词）",
        LANG_EN: "[00:12.34]First lyric line\n[00:16.80]Second lyric line\n(Or paste untimed plain-text lyrics)",
    },
    "mod_align_lang": {LANG_ZH: "打轴语言", LANG_EN: "Alignment Language"},
    "mod_align_model": {LANG_ZH: "对齐模型", LANG_EN: "Alignment Model"},
    "mod_align_btn": {
        LANG_ZH: "AI 自动打轴（纯文本歌词 → 生成带时间戳 LRC）",
        LANG_EN: "AI Auto-Align Lyrics (Plain Text → Timed LRC)",
    },
    "mod_auto_align_plain": {
        LANG_ZH: "塞入纯文本歌词时，打包自动触发 AI 打轴",
        LANG_EN: "Auto-run AI Alignment when building with plain-text lyrics",
    },
    "mod_lyrics_offset": {
        LANG_ZH: "歌词整体时间微调 ms（留空 0；负数提前、正数延后，例：-300）",
        LANG_EN: "Lyrics Global Offset ms (0 = default; negative = earlier, e.g. -300)",
    },
    "acc_paths": {
        LANG_ZH: "或直接粘贴/查看已载入的本地文件路径",
        LANG_EN: "Or Paste / Inspect Loaded Local File Paths",
    },
    "mod_video_path_txt": {LANG_ZH: "视频路径", LANG_EN: "Video Path"},
    "mod_video_path_ph": {
        LANG_ZH: "拖入文件或点击上方载入按钮自动填充",
        LANG_EN: "Drop a file or click Load Latest above",
    },
    "mod_audio_path_txt": {LANG_ZH: "音频路径", LANG_EN: "Audio Path"},
    "mod_audio_path_ph": {LANG_ZH: "留空则从视频自动提取音轨", LANG_EN: "Leave blank to extract audio from video"},
    "mod_ext_dsc_txt": {LANG_ZH: "Extreme .dsc 路径", LANG_EN: "Extreme .dsc Path"},
    "mod_exex_dsc_txt": {LANG_ZH: "EX-Extreme .dsc 路径", LANG_EN: "EX-Extreme .dsc Path"},
    "mod_song_name": {LANG_ZH: "曲名（游戏内显示）", LANG_EN: "Song Title (In-Game Display)"},
    "mod_song_name_ph": {LANG_ZH: "例：千本樱 / 留空自动取文件名", LANG_EN: "e.g. Senbonzakura / blank = filename"},
    "mod_song_name_en": {LANG_ZH: "英文 / 罗马音曲名（可选）", LANG_EN: "English / Romaji Title (Optional)"},
    "mod_song_name_en_ph": {LANG_ZH: "留空与曲名一致", LANG_EN: "Defaults to Song Title"},
    "mod_author": {LANG_ZH: "谱师 / 作者名", LANG_EN: "Charter / Author"},
    "mod_bpm": {LANG_ZH: "显示 BPM（留空自动从 .dsc 读取）", LANG_EN: "Display BPM (Auto from .dsc)"},
    "mod_bpm_ph": {LANG_ZH: "自动", LANG_EN: "Auto"},
    "mod_ext_lv": {LANG_ZH: "Extreme 星级", LANG_EN: "Extreme Star Level"},
    "mod_exex_lv": {LANG_ZH: "EX-Extreme 星级", LANG_EN: "EX-Extreme Star Level"},
    "mod_pack_mode": {
        LANG_ZH: "打包模式（支持单曲独立 Mod / 合集持续追加）",
        LANG_EN: "Packaging Mode (Standalone Single Song / Appendable Song Pack)",
    },
    "mod_pack_folder": {
        LANG_ZH: "合集 Mod 文件夹名（仅追加模式生效）",
        LANG_EN: "Song Pack Folder Name (Append mode only)",
    },
    "mod_manual_pv_id": {
        LANG_ZH: "手动指定 PV ID（强烈建议留空自动防冲突）",
        LANG_EN: "Manual PV ID (Recommended: leave blank for conflict-free auto ID)",
    },
    "mod_manual_pv_id_ph": {
        LANG_ZH: "自动分配 11001+ 无冲突安全编号",
        LANG_EN: "Auto-assigns safe 11001+ ID",
    },
    "mod_game_dir": {
        LANG_ZH: "Mega Mix+ 游戏 mods 目录（自动扫描所有已装 Mod 防止 PV ID 冲突）",
        LANG_EN: "Mega Mix+ mods Directory (Auto-scans all mods to prevent PV ID conflicts)",
    },
    "scan_id_btn": {LANG_ZH: "扫描空闲 PV ID", LANG_EN: "Scan Free PV ID"},
    "mod_export_direct": {
        LANG_ZH: "直接生成到游戏 mods 目录（立即可玩；取消则导出到 gui_output/mods_out）",
        LANG_EN: "Export Directly to Game mods Folder (Uncheck → gui_output/mods_out)",
    },
    "mod_gen_cover": {
        LANG_ZH: "自动生成游戏封面（选歌缩略图 + 曲绘 + 背景）",
        LANG_EN: "Auto-Generate Native 2D Covers (Slanted Thumbnail + Jacket + BG)",
    },
    "acc_video": {
        LANG_ZH: "封面截帧 & 视频转码参数（Criware VP9 .usm）",
        LANG_EN: "Cover Capture & Video Encoding Options (Criware VP9 .usm)",
    },
    "mod_cover_time": {
        LANG_ZH: "MV 自动截帧秒数（留空智能挑副歌亮帧）",
        LANG_EN: "Cover Capture Timestamp s (Blank = smart chorus frame)",
    },
    "mod_cover_time_ph": {LANG_ZH: "留空自动选亮帧，例如填 35", LANG_EN: "Blank = auto highlight, e.g. 35"},
    "mod_video_res": {LANG_ZH: "最大分辨率", LANG_EN: "Max Resolution"},
    "mod_video_bitrate": {
        LANG_ZH: "视频码率上限（防高动态 MV 体积虚胖）",
        LANG_EN: "Max Video Bitrate (Prevents bloated USM sizes)",
    },
    "mod_video_crf": {
        LANG_ZH: "VP9 画质 CRF（24高清 / 28均衡 / 32小体积）",
        LANG_EN: "VP9 Quality CRF (24 High / 28 Balanced / 32 Compact)",
    },
    "mod_build_btn": {
        LANG_ZH: "一键合成 Mega Mix+ Mod（自动转 .usm + .ogg + 生成封面 + 写 mod_pv_db）",
        LANG_EN: "Build Mega Mix+ Mod (.usm + .ogg + 2D Covers + mod_pv_db)",
    },
    "mod_status_log": {
        LANG_ZH: "Mod 合成日志与 PV ID 冲突检测报告",
        LANG_EN: "Mod Build Log & PV ID Conflict Report",
    },
    "mod_cover_preview": {
        LANG_ZH: "已生成封面预览（选歌缩略图 / 曲绘）",
        LANG_EN: "Generated Cover Preview (Thumbnail / Jacket)",
    },
    "mod_out_folder_box": {LANG_ZH: "最新 Mod 目录", LANG_EN: "Latest Mod Folder"},
    "open_mod_folder_btn": {LANG_ZH: "打开生成好的 Mod 目录", LANG_EN: "Open Mod Folder"},
}


def L(key: str, lang: str = DEFAULT_LANG) -> str:
    item = UI_LABELS[key]
    return item.get(lang, item[LANG_ZH])
