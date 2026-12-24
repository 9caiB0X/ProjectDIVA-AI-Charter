# Project DIVA Mega Mix+ AI Auto-Charter & One-Click Mod Builder

<p>
  <a href="https://space.bilibili.com/431800225">
    <img src="https://img.shields.io/badge/Author-KuRnTa-39c5bb?style=for-the-badge" alt="Author KuRnTa">
  </a>
  <a href="https://space.bilibili.com/431800225">
    <img src="https://img.shields.io/badge/Bilibili-KuRnTa-fb7299?style=for-the-badge&logo=bilibili&logoColor=white" alt="Bilibili KuRnTa">
  </a>
  <img src="https://img.shields.io/badge/Game-Project_DIVA_Mega_Mix+-0ea5e9?style=for-the-badge" alt="Mega Mix+">
  <img src="https://img.shields.io/badge/License-Free_%26_Open_Source-22c55e?style=for-the-badge" alt="Free & Open Source">
</p>

<p>
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <b>English</b>
</p>

> **Author: KuRnTa** | **Bilibili: [https://space.bilibili.com/431800225](https://space.bilibili.com/431800225)**
>
> An end-to-end **AI Auto-Charter & One-Click Playable Mod Builder for *Hatsune Miku: Project DIVA Mega Mix+***.
> Drop in any song audio or MV video to automatically run: **Dual-Stem Autoregressive Beat/Rhythm Extraction → Official SEGA T0 Style Pattern Layout → Optional Plain-Text Lyrics AI Forced Alignment → One-Click Playable Mega Mix+ Mod Packaging (`.usm` MV, `.ogg` Audio, Native Slanted 2D Covers/Thumbnails, Dual-Difficulty `.dsc`, and In-Game Subtitles)**.
>
> **Notice**: Released free and open-source by **KuRnTa** for personal learning and custom charting. **Commercial repackaging or reselling is strictly prohibited.** If you feature this project in videos or derivative releases, please credit **KuRnTa** with the Bilibili link above.

---

## Key Features

### 1. Decoupled Two-Stage AI Charting (`Tab 1`)
- **Stage-1 · Dual-Stem Rhythm Model (216.5M params)**: Full-parameter fine-tuned from `Mapperatorinator-v32` with a `BS-Roformer` dual-stem vocal residual adapter (preserving true mix/vocal relative loudness physics). Supports **Balanced (`2/5` vocal + `3/5` instrumental consensus)** and **High-Recall Anti-Miss (`2/7` consensus)** presets, **Opening `+2.5s` Dual-Perspective Recall**, **Per-Window Dynamic VRAM Batching & OOM Auto-Recovery** (runs smoothly on 8 GB GPUs like RTX 3060 Ti), and **Split Intro/Outro `SilenceGate`**.
- **Stage-2 · Official SEGA T0 Layout Transformer (26.3M params)**: 6+6 Encoder-Decoder Transformer trained exclusively on 294 official SEGA T0 charts (422 `extreme` + `ex_extreme` charts). **Locks 100% of Stage-1 beat timestamps untouched** while generating authentic button colors (`△ ○ × □`), 2/3/4-note chords, holds, classic no-slide `Extreme` or tasteful official slides/chain-slides (`type=15/16`), 12k official 2D screen grid coordinates, and fly-in angles.
- **One-Click Standard Dual Difficulty**: When `EX-Extreme` is selected, automatically reuses the cached Stage-1 beats (~15s) to also generate a companion standard `Extreme` chart (no slides) so the packaged Mod follows standard dual-difficulty (`index 0` Extreme + `index 1` EX-Extreme, `length=2`).
- **Advanced Stem Assist**: Beyond default automatic `BS-Roformer`, supports 5 modes including **Mix + Official Off-Vocal Auto-Alignment Cancellation** (GCC-PHAT millisecond alignment + IRLS STFT `H(f)`), **Custom Vocal + Instrumental Pair**, **Vocal-Only**, and **Instrumental-Only**.

### 2. One-Click Mega Mix+ Playable Mod Builder (`Tab 2`)
- **Automatic Conflict-Free PV ID Allocation**: Scans all installed Mods in your Mega Mix+ `mods/` folder to avoid official and occupied IDs, automatically assigning free IDs from `11001+` (manual ID input with conflict checks also supported). Supports both **Standalone Single-Song Mods** and **Appendable Song-Pack Mods**.
- **Automated Audio / Video Transcoding & DSC Patching**:
  - Video → `FFmpeg libvpx-vp9` (10 Mbps / 6 Mbps / uncapped presets) + `WannaCRI` unencrypted Criware `.usm` (`movie_file_name=rom/movie/pv_XXXXX.usm`);
  - Audio → `44.1 kHz` stereo `.ogg` (with `ffprobe` silent-video pre-check & clear UI warning if an `.mp4` has no audio stream);
  - `.dsc` → Automatically injects `CHANGE_FIELD`, `MIKU_DISP`, `MOVIE_PLAY`, `MOVIE_DISP`, `PV_END`, and dynamically scales early-opening `TARGET_FLYING_TIME`.
- **Pure-Python Native SEGA 2D Covers & Slanted Thumbnails**: No external tools required. Uses your custom image or automatically extracts an anti-whiteout/anti-blackout highlight frame from the MV to build:
  - `rom/2d/spr_sel_pvtmb.farc` (`128×64` song-list thumbnail with 4× anti-aliased native SEGA slanted parallelogram mask, fully compatible with `MegaMixThumbnailManager`)
  - `rom/2d/spr_sel_pv{id}.farc` (`1280×720` song-select background + `500×500` jacket cover)
  - `rom/2d/mod_spr_db.bin` (exact `diva_murmur_hash` & official `0x000011AF` Set ID)
- **In-Game Lyrics Subtitles & Plain-Text AI Forced Alignment**:
  - Imports `.lrc` / `.srt` (auto-detects UTF-8 / GBK / Shift-JIS, merges same-timestamp bilingual lines for `LyricsPatch.dll`, supports global millisecond offset);
  - Only have plain-text `.txt` lyrics without timestamps? Built-in `stable-ts` (Whisper cross-attention DTW forced alignment) aligns your lyrics directly against the vocal stem in ~5–10s while preserving exact lines and skipping header metadata (`Title/Lyrics/Music/Arrangement`).

---

## System Requirements & GPU Compatibility

- **OS**: Windows 10 / 11 (recommended) or Linux
- **Prerequisites**: Python 3.10–3.12, `FFmpeg` / `FFprobe` (on system `PATH`), `Git`
- **GPU Compatibility**:
  | GPU | Status | Notes |
  | --- | --- | --- |
  | **NVIDIA RTX 50-Series** (5070 / 5080 / 5090) | ✅ Supported | `1_一键安装环境.bat` auto-detects `sm_120` (`compute_cap >= 12.0`) and installs `cu128` PyTorch |
  | **NVIDIA RTX 40 / 30 / 20-Series** (≥ 8 GB VRAM recommended) | ✅ Supported | Installs `cu124` PyTorch automatically; ~1–2 min/song on RTX 3060 Ti 8 GB |
  | **Older NVIDIA GPUs** (GTX 16 / 10-Series, ≥ 6 GB VRAM) | ⚠️ Basic Support | Runs CUDA; automatically steps down to `batch=1` when VRAM is tight |
  | **AMD Radeon (Windows) / Intel GPUs** | ❌ No GPU Acceleration | PyTorch lacks universal Windows ROCm wheels; falls back to slow CPU inference (~15–30 min/song, not recommended). Linux AMD users can manually install ROCm PyTorch. |
- **VRAM Tip (for 8 GB GPUs)**: Built-in **per-window free-VRAM monitoring + CUDA OOM auto-downshift (`5 → 3 → 1`)** prevents crashes even if you browse or watch videos mid-run. Still, avoid running heavy 3D games or high-bitrate hardware-decoded video simultaneously to prevent Windows shared-RAM slowdown.
- **Network & Proxy Auto-Detection (Global-Friendly)**:
  - Both the installer and Web UI run a fast 3–4s connectivity probe: **overseas users and proxy/VPN users stay on 100% official endpoints (PyPI / PyTorch / HuggingFace / GitHub)**;
  - Only when direct connections to `pypi.org` or `huggingface.co` fail does it automatically fall back to Tsinghua PyPI / `hf-mirror.com`;
  - On first run, `BS-Roformer` (~639 MB) is downloaded once from GitHub and cached in `%USERPROFILE%\.cache\audio-separator-models\` — **after caching, charting works completely offline**.

---

## Quick Start in 3 Steps (Windows — No Command Line Needed!)

> Make sure you have [Python 3.10–3.12](https://www.python.org/downloads/release/python-31011/) (check `Add Python to PATH` during install) and `FFmpeg` (`winget install Gyan.FFmpeg` in PowerShell).

1. **Download Code**: Click the green **`<> Code`** → **`Download ZIP`** button at the top right, and extract to a clean folder (e.g. `D:\ProjectDIVA-AI-Charter`).
2. **Download Model Weights**: Go to the **[Releases page](https://github.com/9caiB0X/ProjectDIVA-AI-Charter/releases)** and **drop the weight `.zip` file(s) directly into the extracted project root folder** (no manual unzipping needed — auto-extracted on launch):
   - Default `v2_final` mode: download **`DIVA_AI_weights_core.zip`** (864 MB).
   - **Full weights bundle** (adds the optional classic `v2_t0ft` checkpoint): download **BOTH `DIVA_AI_weights_core.zip` and `DIVA_AI_weights_t0ft_optional.zip`**.
3. **One-Click Install & Launch**:
   - First time only: double-click **`1_一键安装环境.bat`** to automatically create an isolated `.venv`, install the right CUDA PyTorch (`cu128` for RTX 50-series, `cu124` for others), install dependencies, and run deep import self-checks (~3–5 min).
   - Every time after: double-click **`2_启动工作台.bat`** — the Web UI will open automatically in your browser!

---

## Manual / Conda Installation (Advanced / Linux)

### 1. Clone the Repository (Includes MIT-Licensed `osuT5`)
```bash
git clone https://github.com/9caiB0X/ProjectDIVA-AI-Charter.git
cd ProjectDIVA-AI-Charter
```

### 2. Create Environment & Install Dependencies
```bash
conda create -n diva-ai python=3.10 -y
conda activate diva-ai

# Install PyTorch matching your GPU architecture:
# RTX 40 / 30 / 20-Series (CUDA 12.4):
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# RTX 50-Series / Blackwell sm_120 (CUDA 12.8):
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# Install project dependencies
pip install -r requirements.txt
```

### 3. Download Model Weights
Download **`DIVA_AI_weights_core.zip`** (and optionally **`DIVA_AI_weights_t0ft_optional.zip`**) from **[Releases](https://github.com/9caiB0X/ProjectDIVA-AI-Charter/releases)** and place them in the repository root (auto-extracted on startup, or extract manually into `diva_v32/checkpoints/`).
> On first vocal separation / plain-text lyric alignment, `BS-Roformer` and `Whisper-small` weights are automatically downloaded and cached locally.

### 4. Launch the Web UI
```bash
python diva_pipeline_ui.py
```
Or double-click `2_启动工作台.bat` / `start_diva_gui.bat` on Windows, then open the printed local URL (default `http://127.0.0.1:7861`).

#### Optional Environment Variables
| Variable | Description |
| --- | --- |
| `DIVA_MODS_DIR` | Custom Mega Mix+ `mods` directory (auto-scans `C:`–`H:` Steam libraries if unset) |
| `DIVA_INFER_PYTHON` | Custom inference Python path for split-environment setups (unneeded in single `.venv`) |
| `DIVA_SEP_PYTHON` | Custom `audio-separator` Python path for split-environment setups (unneeded in single `.venv`) |

---

## Project Structure

```text
├── diva_pipeline_ui.py          # Gradio Web UI (AI Auto-Charter + Mod Builder tabs)
├── diva_mod_builder.py          # Mega Mix+ Mod packager (USM / OGG / DSC / 2D Covers / Lyrics)
├── osu_to_diva.py               # .osu/.osz to DIVA .dsc converter & binary DSC protocol
├── extract_vocals.py            # BS-Roformer vocal & instrumental stem separation wrapper
├── vocal_to_diva.py             # Optional SOME singing-to-MIDI charting pipeline
├── mapperatorinator_to_diva.py  # Optional vanilla Mapperatorinator V32 pipeline
├── 1_一键安装环境.bat           # Windows one-click .venv + CUDA PyTorch installer
├── 2_启动工作台.bat             # Windows one-click Web UI launcher
└── diva_v32/
    ├── dual_stem_model.py       # Stage-1 Dual-Stem Vocal Residual Adapter architecture
    ├── infer_diva_rhythm.py     # Stage-1 consensus charting, Off-Vocal alignment, dynamic VRAM batching
    ├── layout_model.py          # Stage-2 Official SEGA T0 6+6 Transformer layout model
    ├── infer_diva_full.py       # End-to-end Stage-1 + Stage-2 inference pipeline
    ├── align_lyrics.py          # Plain-text lyrics Whisper DTW forced alignment
    ├── train_diva_rhythm.py     # Stage-1 dual-stem rhythm training script
    ├── train_diva_layout.py     # Stage-2 SEGA T0 layout training script
    └── build_t0_layout_cache.py # Stage-2 SEGA T0 training dataset builder
```

---

## Credits & License

- **Original Author**: **KuRnTa** (Bilibili: [https://space.bilibili.com/431800225](https://space.bilibili.com/431800225))
- Thanks to [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator), [python-audio-separator (BS-Roformer)](https://github.com/nomadkaraoke/python-audio-separator), [WannaCRI](https://github.com/donmai-me/WannaCRI), [stable-ts](https://github.com/jianfch/stable-ts), and the Project DIVA modding community.
- Completely free and open-source (see `LICENSE`). Contains no game binaries, official charts, or copyrighted audio/video assets.
