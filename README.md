# Project DIVA Mega Mix+ AI Auto-Charter & One-Click Mod Builder

<p>
  <a href="https://space.bilibili.com/431800225">
    <img src="https://img.shields.io/badge/Author-KuRnTa-39c5bb?style=for-the-badge" alt="Author KuRnTa">
  </a>
  <a href="https://space.bilibili.com/431800225">
    <img src="https://img.shields.io/badge/Bilibili-主页关注_KuRnTa-fb7299?style=for-the-badge&logo=bilibili&logoColor=white" alt="Bilibili KuRnTa">
  </a>
  <img src="https://img.shields.io/badge/Game-Project_DIVA_Mega_Mix+-0ea5e9?style=for-the-badge" alt="Mega Mix+">
  <img src="https://img.shields.io/badge/License-Free_%26_Open_Source-22c55e?style=for-the-badge" alt="Free & Open Source">
</p>

<p>
  <b>简体中文</b> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

> **作者：KuRnTa** ｜ **B 站主页：[https://space.bilibili.com/431800225](https://space.bilibili.com/431800225)**
>
> 端到端 **《初音未来：歌姬计划 Mega Mix+》AI 自动制谱与一键合成可玩 Mod 工作台**。
> 拖入任意原曲音频或 MV 视频，全自动完成：**双轨人声自回归采音 → SEGA 官方 T0 风格排键 → 可选纯文本歌词 AI 自动打轴 → 一键打包带 MV / 原生斜切缩略图 / 曲绘背景 / 游玩字幕的 Mega Mix+ Mod**。
>
> **声明**：本项目由 **KuRnTa** 免费开源发布，仅供个人学习与自制谱创作交流，**严禁任何形式的付费打包倒卖**；若你在视频或二次分发中使用了本项目，欢迎注明原作者 **KuRnTa** 及 B 站主页链接。

---

## 核心特性

### 1. 二阶段解耦 AI 制谱（`Tab 1`）
- **Stage-1 · 双轨纯采音模型（216.5M 参数）**：基于 `Mapperatorinator-v32` 全量解冻微调，接入 `BS-Roformer` 双轨人声残差适配器（保留真实人声/伴奏相对响度物理关系），支持 **均衡（2/5 票 + 纯伴奏 3/5 票）** 与 **防漏音高召回（2/7 票）** 切换；内置 **首窗 `+2.5s` 双视角补采** 防开头漏音、**8GB 显存分批防爆（RTX 3060 Ti 可流畅跑）**、以及 **开头轻柔淡入 / 结尾余振截断 `SilenceGate`**。
- **Stage-2 · SEGA 官方 T0 排键美化模型（26.3M 参数）**：纯 294 首 SEGA 官方 T0 曲目（422 张 `extreme + ex_extreme` 谱面）训练的 6+6 双向编码器 + 自回归解码器。**100% 锁定一阶段拍点时间戳不动**，自动生成按键花色（`△ ○ × □`）、多押（2/3/4 押）、长条、经典无滑键或官方点缀滑键/链滑（标准 `type=15/16`）、12k 官方 2D 网格坐标与飞入角度，支持 **15 秒复用一阶段拍点极速重排**。
- **高级分轨辅助**：除默认自动 `BS-Roformer` 外，还支持 **原曲 + 官方 Off-Vocal 纯伴奏自动毫秒级对齐抵消**、**自定义纯人声 + 纯伴奏双轨**、**纯人声**、**纯伴奏** 共 5 种模式。

### 2. 一键合成 Mega Mix+ 可玩 Mod（`Tab 2`）
- **PV ID 全自动防冲突**：自动扫描你游戏 `mods/` 目录下所有已安装 Mod，避开官方与全部已占编号，从 `11001+` 安全区间自动分配无冲突 PV ID（也支持手动指定并自动冲突拦截），支持 **独立单曲 Mod** 与 **合集持续追加 Mod**。
- **全自动音视频转码封装**：视频经 `FFmpeg libvpx-vp9`（支持 10M / 6M / 不封顶码率控制）+ `WannaCRI` 封装为 Mega Mix+ 原生非加密 Criware `.usm`；音频转 `44.1 kHz 立体声 .ogg`；`.dsc` 自动注入 `CHANGE_FIELD`、`MIKU_DISP`、`MOVIE_PLAY`、`MOVIE_DISP`、`PV_END`（无 `BAR_TIME_SET` 干扰，极早开场音符自动动态缩短首拍飞入时间）。
- **纯 Python 生成原生 SEGA 2D 封面与斜切缩略图**：无需外部工具，支持自定义封面或自动从 MV 避开黑屏/白屏抽取高亮帧，直接生成：
  - `rom/2d/spr_sel_pvtmb.farc`（`128×64` 选歌列表缩略图，内置 4× 抗锯齿原生 SEGA 斜切平行四边形蒙版，完整兼容 `MegaMixThumbnailManager`）
  - `rom/2d/spr_sel_pv{id}.farc`（`1280×720` 选歌背景 + `500×500` 专辑曲绘）
  - `rom/2d/mod_spr_db.bin`（精确 `diva_murmur_hash` 与官方 `0x000011AF` Set ID）
- **游玩歌词字幕 + 纯文本 AI 自动打轴**：
  - 支持 `.lrc` / `.srt` 导入（自动识别 UTF-8 / GBK / Shift-JIS 编码，自动合并同时间戳双语两行，兼容 `LyricsPatch.dll`），支持整体毫秒微调；
  - 只有无时间轴的纯文本 `.txt` 歌词？内置 `stable-ts`（Whisper 跨注意力 DTW 强制对齐）一键在 ~5–10 秒内对着纯人声轨自动打轴生成精准 `.lrc`，100% 保留原词原行，自动过滤 `曲名 / 作詞 / 作曲 / 編曲` 抬头行。

---

## 环境要求与显卡支持

- **操作系统**：Windows 10 / 11（推荐）或 Linux
- **基础工具**：Python 3.10–3.12、`FFmpeg` / `FFprobe`（需加入系统 `PATH`）、`Git`
- **显卡兼容性**：
  | 显卡类型 | 支持状态 | 说明 |
  | --- | --- | --- |
  | **NVIDIA RTX 50 系**（5070 / 5080 / 5090） | ✅ 原生支持 | `1_一键安装环境.bat` 自动识别 `sm_120` 并安装 `cu128` PyTorch |
  | **NVIDIA RTX 40 / 30 / 20 系**（推荐显存 ≥ 8 GB） | ✅ 原生支持 | 自动安装 `cu124` PyTorch；实测 RTX 3060 Ti 8GB 约 1–2 分钟/首 |
  | **NVIDIA 老卡**（GTX 16 系 / 10 系，显存 ≥ 6 GB） | ⚠️ 基本支持 | 可跑 CUDA，显存紧张时自动降档至 `batch=1` 防爆 |
  | **AMD（A 卡）— Windows / Intel 核显与独显** | ❌ 暂不支持 GPU 加速 | Windows 下 PyTorch 无通用 ROCm 轮子，会回退 CPU 慢跑（约 15–30 分钟/首，不推荐）；Linux A 卡可自行配置 ROCm 版 PyTorch |
- **显存占用提示（8 GB 显卡必看）**：程序内置**逐窗实时剩余显存监测 + CUDA OOM 自动降批（`5 → 3 → 1`）**，即使中途开网页/刷视频导致显存吃紧也会自动降档防止爆显存报错；但仍建议跑谱期间**尽量不要同时运行大型 3D 游戏或高码率硬件解码视频**，避免触发 Windows 共享内存拖慢速度。
- **网络与代理说明（海内外自适应，不强行写死国内源）**：
  - 安装脚本与工作台启动时会自动做 3–4 秒连通性探测：**海外用户或已开代理/梯子时全程走官方源（PyPI / PyTorch / HuggingFace / GitHub）**；
  - 若国内未开代理导致无法直连 `pypi.org` / `huggingface.co`，安装脚本会自动回退清华 PyPI 镜像，工作台自动启用 `HF_ENDPOINT=https://hf-mirror.com`；
  - 首次运行人声分离需自动下载一次 `BS-Roformer` 模型（缓存于 `%USERPROFILE%\.cache\audio-separator-models\`），若未缓存且无法直连 GitHub 会提前明确报错提示（避免无限卡死），**缓存成功后以后可完全离线运行**。

---

## 新手 3 步极速上手（Windows，不用敲任何命令！）

> 仅需电脑提前装好 [Python 3.10–3.12](https://www.python.org/downloads/release/python-31011/)（安装时勾选 `Add Python to PATH`）和 `FFmpeg`（终端运行 `winget install Gyan.FFmpeg` 一键装好）。

1. **下载代码**：点击本页面右上角绿色 **`<> Code`** → **`Download ZIP`**，解压到任意英文路径（例如 `D:\ProjectDIVA-AI-Charter`）。
2. **下载模型权重**：前往 **[Releases 页面](https://github.com/9caiB0X/ProjectDIVA-AI-Charter/releases)** 下载权重包，**直接把压缩包扔进刚才解压好的文件夹根目录即可**（启动时会自动解压并防套娃自动找到权重）：
   - 仅使用默认「全能高速版 v2_final」：下载 **`DIVA_AI_weights_core.zip`**（864 MB）；
   - **完整权重包（含「经典官方精修 v2_t0ft」双底座）**：需同时下载 **`DIVA_AI_weights_core.zip`** 和 **`DIVA_AI_weights_t0ft_optional.zip`** 两个压缩包。
3. **一键安装 & 启动**：
   - 首次使用：双击 **`1_一键安装环境.bat`**，脚本会自动检测显卡型号（RTX 50 系自动装 `cu128`，其他 N 卡装 `cu124`），创建独立 `.venv` 并完成深层导入自检（约 3–5 分钟，不污染系统 Python）。
   - 以后每次使用：直接双击 **`2_启动工作台.bat`**，浏览器会自动打开工作台界面！

---

## 开发者 / Conda 手动安装（进阶）

### 1. 克隆本仓库（已内置 MIT 许可的 `osuT5` 骨架代码，开箱即用）
```bash
git clone https://github.com/9caiB0X/ProjectDIVA-AI-Charter.git
cd ProjectDIVA-AI-Charter
```

### 2. 创建 Python 3.10 环境并安装依赖
```bash
conda create -n diva-ai python=3.10 -y
conda activate diva-ai

# 按你的显卡架构安装 PyTorch（RTX 50 系 sm_120 请用 cu128；RTX 40/30/20 系用 cu124）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
# RTX 5070 / 5080 / 5090 请改用：
# pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128

# 安装项目依赖
pip install -r requirements.txt
```

### 3. 下载预训练模型权重
前往本仓库的 **[Releases 页面](https://github.com/9caiB0X/ProjectDIVA-AI-Charter/releases)** 下载 `DIVA_AI_weights_core.zip` 直接放入仓库根目录（启动时自动解压，也支持自行解压到 `diva_v32/checkpoints/`）。
> 首次运行人声分离与纯文本歌词打轴时，`BS-Roformer` 和 `Whisper-small` 权重会自动下载并缓存到本地。

### 4. 启动可视化工作台
```bash
python diva_pipeline_ui.py
```
或在 Windows 下直接双击 `2_启动工作台.bat`（或 `start_diva_gui.bat`），浏览器打开终端输出的本地地址（默认 `http://127.0.0.1:7861`）即可使用。

#### 可选环境变量
| 变量名 | 说明 |
| --- | --- |
| `DIVA_MODS_DIR` | 手动指定 Mega Mix+ 游戏 `mods` 目录（留空会自动扫描 `C:`–`H:` Steam 库） |
| `DIVA_INFER_PYTHON` | 若采用双环境部署，指定推理环境 Python 路径（单环境无需设置） |
| `DIVA_SEP_PYTHON` | 若采用双环境部署，指定 `audio-separator` 环境 Python 路径（单环境无需设置） |

---

## 目录说明

```text
├── diva_pipeline_ui.py          # Gradio 暗黑玻璃拟态主工作台（AI 制谱 + Mod 打包双页）
├── diva_mod_builder.py          # Mega Mix+ Mod 打包引擎（USM/OGG/DSC/原生2D封面/歌词注入）
├── osu_to_diva.py               # .osu/.osz 转 DIVA .dsc 转换与二进制协议定义
├── extract_vocals.py            # BS-Roformer 人声与伴奏分离封装
├── vocal_to_diva.py             # 备选 SOME 歌声转 MIDI 制谱链路
├── mapperatorinator_to_diva.py  # 备选 Mapperatorinator V32 原版直出链路
├── start_diva_gui.bat           # Windows 一键启动脚本
└── diva_v32/
    ├── dual_stem_model.py       # Stage-1 双轨人声残差适配器模型定义
    ├── infer_diva_rhythm.py     # Stage-1 多路共识采音、Off-Vocal对齐抵消、开头双视角补采
    ├── layout_model.py          # Stage-2 SEGA 官方 T0 6+6 Transformer 排键模型
    ├── infer_diva_full.py       # Stage-1 + Stage-2 端到端串联推理
    ├── align_lyrics.py          # 纯文本歌词 Whisper DTW 强制对齐打轴脚本
    ├── train_diva_rhythm.py     # Stage-1 双轨采音微调训练脚本
    ├── train_diva_layout.py     # Stage-2 SEGA T0 排键训练脚本
    └── build_t0_layout_cache.py # SEGA 官方 T0 排键训练数据预处理脚本
```

---

## 致谢与版权声明

- **原创作者**：**KuRnTa**（B 站主页：[https://space.bilibili.com/431800225](https://space.bilibili.com/431800225)）
- 感谢 [Mapperatorinator](https://github.com/OliBomby/Mapperatorinator)、[python-audio-separator (BS-Roformer)](https://github.com/nomadkaraoke/python-audio-separator)、[WannaCRI](https://github.com/donmai-me/WannaCRI)、[stable-ts](https://github.com/jianfch/stable-ts) 以及 Project DIVA 社区工具生态。
- 本项目完全免费开源（详见 `LICENSE`），不包含任何游戏本体文件、官方谱面数据或受版权保护的音视频素材。
