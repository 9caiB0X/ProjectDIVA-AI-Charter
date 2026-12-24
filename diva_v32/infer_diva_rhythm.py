"""Tri-Stem (Full-Mix + BS-Roformer Vocals + Demucs Drums) Rhythm-Only DIVA-V32 inference.

Features:
- Auto-separates and caches BS-Roformer vocals + Demucs htdemucs drums (same mix_peak relative scaling).
- 3.0s intro silence pad (--intro-pad-s 3.0) so song openings (0-6s) land mid-window instead of t=0 edge.
- 5-candidate 2-vote consensus decoding (--ensemble 5 --min-votes 2) eliminates random missed notes.
- Auto-BPM & beat-phase detection from generated hits + dynamic 1-bar flying_time + gentle ±12ms micro-snap.

Usage:
    python diva_v32/infer_diva_rhythm.py "song.mp3" \
        --ckpt diva_v32/checkpoints/rhythm_tri_v3/best_rhythm_v32 --diff ex_extreme
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from transformers import LogitsProcessorList

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _cand in (SCRIPT_DIR, ROOT_DIR, ROOT_DIR / "Mapperatorinator" / "osuT5"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import osu_to_diva
from dual_stem_model import (
    DENSITY_AUTO_BIN,
    DualStemV32,
    RhythmHit,
    RhythmV32Codec,
    V32_SR,
    V32_WIN_MS,
    V32_WIN_SAMPLES,
)
from train_diva_rhythm import RhythmGrammarLogitsProcessor

def _detect_separator_python() -> Path:
    env_p = os.environ.get("DIVA_SEP_PYTHON", "").strip()
    if env_p and Path(env_p).is_file():
        return Path(env_p)
    try:
        import importlib.util
        if importlib.util.find_spec("audio_separator") is not None:
            return Path(sys.executable)
    except Exception:
        pass
    cur = Path(sys.executable)
    for parent in (cur.parent.parent, Path.home() / "anaconda3" / "envs", Path.home() / "miniconda3" / "envs"):
        cand = parent / "mug-diffusion" / ("python.exe" if os.name == "nt" else "bin/python")
        if cand.is_file():
            return cand
    return cur


MUG_PYTHON = _detect_separator_python()
SERPENTINE_Y = (115_000, 145_000, 130_000)


def decode_audio_16k_raw(audio_path: Path) -> np.ndarray:
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        res = subprocess.run(
            [ffmpeg_bin, "-v", "error", "-i", str(audio_path), "-ac", "1", "-ar", str(V32_SR), "-f", "f32le", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(f"ffmpeg decode failed: {res.stderr.decode(errors='ignore')[:200]}")
        y = np.frombuffer(res.stdout, dtype=np.float32).copy()
    else:
        y, _ = sf.read(str(audio_path), dtype="float32", always_2d=False)
        if y.ndim == 2:
            y = y.mean(axis=1)
    return y.astype(np.float32, copy=False)


def decode_audio_triplet_16k(
    mix_path: Path, voc_path: Path | None, drum_path: Path | None = None
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Scale mix, vocal, and drum by the SAME mix_peak (matches training relative-loudness physics!)."""
    y_mix = decode_audio_16k_raw(mix_path)
    mix_peak = float(np.max(np.abs(y_mix))) if len(y_mix) else 0.0
    scale = (1.0 / mix_peak) if mix_peak > 1e-6 else 1.0
    y_mix = y_mix * scale
    y_voc = np.clip(decode_audio_16k_raw(voc_path) * scale, -1.5, 1.5) if voc_path is not None else None
    y_drm = np.clip(decode_audio_16k_raw(drum_path) * scale, -1.5, 1.5) if drum_path is not None else None
    return y_mix, y_voc, y_drm


def extract_vocal_from_mix_and_inst(
    mix_path: Path,
    inst_path: Path,
    *,
    cache_dir: Path,
    stem_name: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, float | str]]:
    """Align official off-vocal (inst_path) to full mix (mix_path) via GCC-PHAT and extract vocals.

    - Handles arbitrary intro/outro time offsets between MV/MP4 and studio off-vocal WAV.
    - Uses 2-pass IRLS complex STFT transfer function H(f) to compensate EQ, gain, polarity,
      and sub-sample delay, followed by a soft Wiener mask to remove faint AAC/limiter ghosts.
    - Preserves exact training relative-loudness physics (both mix and vocal scaled by mix_peak).
    - Automatically falls back to hybrid BS-Roformer+gate (partial AAC cancellation) or pure
      BS-Roformer (mismatched tracks) so it never degrades quality.
    """
    t0 = time.time()
    y_mix_raw = decode_audio_16k_raw(mix_path)
    y_inst_raw = decode_audio_16k_raw(inst_path)
    n_mix = len(y_mix_raw)
    n_inst = len(y_inst_raw)

    mix_peak = float(np.max(np.abs(y_mix_raw))) if n_mix else 0.0
    scale = (1.0 / mix_peak) if mix_peak > 1e-6 else 1.0
    y_mix_scaled = (y_mix_raw * scale).astype(np.float32, copy=False)

    cache_dir.mkdir(parents=True, exist_ok=True)
    bs_cache_ogg = cache_dir / f"{stem_name}_vocals_16k.ogg"
    offvoc_ogg = cache_dir / f"{stem_name}_vocals_offvocal_16k.ogg"

    if n_mix < V32_SR or n_inst < V32_SR:
        print("[OffVocal] Audio too short for alignment -> falling back to BS-Roformer.")
        voc_p = ensure_vocal_stem_16k(mix_path, bs_cache_ogg)
        y_voc = np.clip(decode_audio_16k_raw(voc_p) * scale, -1.5, 1.5).astype(np.float32, copy=False)
        return y_mix_scaled, y_voc, {"method": "bs_fallback_short", "lag_ms": 0.0, "corr": 0.0, "cancel_p80_db": 0.0}

    # 1) Exact sample-level lag estimation via GCC-PHAT (cap search length to 300s for bounded RAM)
    max_cc_len = 300 * V32_SR
    m_cc = y_mix_raw[: min(n_mix, max_cc_len)].astype(np.float32, copy=False)
    i_cc = y_inst_raw[: min(n_inst, max_cc_len)].astype(np.float32, copy=False)
    n_fft_cc = 1 << int(np.ceil(np.log2(max(2, len(m_cc) + len(i_cc)))))
    F_m = np.fft.rfft(m_cc, n=n_fft_cc)
    F_i = np.fft.rfft(i_cc, n=n_fft_cc)
    X = F_m * np.conj(F_i)
    cc = np.fft.irfft(X / (np.abs(X) + 1e-8), n=n_fft_cc)
    peak_idx = int(np.argmax(np.abs(cc)))
    lag = peak_idx if peak_idx <= (n_fft_cc // 2) else (peak_idx - n_fft_cc)
    lag_ms = lag * 1000.0 / float(V32_SR)

    # Shift inst onto mix timeline: y_inst_al[t] = y_inst_raw[t - lag]
    y_inst_al = np.zeros(n_mix, dtype=np.float32)
    if lag >= 0:
        ov_len = min(n_mix - lag, n_inst)
        if ov_len > 0:
            y_inst_al[lag : lag + ov_len] = y_inst_raw[:ov_len]
    else:
        src_start = -lag
        ov_len = min(n_mix, n_inst - src_start)
        if ov_len > 0:
            y_inst_al[:ov_len] = y_inst_raw[src_start : src_start + ov_len]

    ov_lo = max(0, lag)
    ov_hi = min(n_mix, lag + n_inst)
    if (ov_hi - ov_lo) < V32_SR:
        corr = 0.0
    else:
        m_ov = y_mix_raw[ov_lo:ov_hi]
        i_ov = y_inst_al[ov_lo:ov_hi]
        denom = float(np.linalg.norm(m_ov) * np.linalg.norm(i_ov)) + 1e-9
        corr = float(np.dot(m_ov, i_ov) / denom)

    if abs(corr) < 0.22:
        print(
            f"[OffVocal] Alignment correlation too low (corr={corr:+.3f}, lag={lag_ms:+.1f}ms) — "
            f"tracks may have different arrangement/tempo/pitch; falling back to BS-Roformer."
        )
        voc_p = ensure_vocal_stem_16k(mix_path, bs_cache_ogg)
        y_voc = np.clip(decode_audio_16k_raw(voc_p) * scale, -1.5, 1.5).astype(np.float32, copy=False)
        return y_mix_scaled, y_voc, {"method": "bs_fallback_mismatch", "lag_ms": round(lag_ms, 2), "corr": round(corr, 4), "cancel_p80_db": 0.0}

    # 2) STFT 2-pass IRLS complex transfer function H(f) + Soft Wiener residual
    n_fft = 1024
    hop = 256
    win = torch.hann_window(n_fft)
    M = torch.stft(torch.from_numpy(y_mix_raw), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    I = torch.stft(torch.from_numpy(y_inst_al), n_fft=n_fft, hop_length=hop, window=win, return_complex=True)
    I_pow = I.real.square() + I.imag.square()

    H = (M * I.conj()).sum(dim=-1, keepdim=True) / (I_pow.sum(dim=-1, keepdim=True) + 1e-6)
    H_abs = H.abs().clamp(min=1e-9)
    H = H * (H_abs.clamp(max=4.0) / H_abs)

    # Pass 2: down-weight vocal frames so vocals don't bias H(f)
    R0 = M - H * I
    R0_pow = R0.real.square() + R0.imag.square()
    w = 1.0 / (R0_pow + 0.05 * I_pow + 1e-6)
    H = (w * M * I.conj()).sum(dim=-1, keepdim=True) / ((w * I_pow).sum(dim=-1, keepdim=True) + 1e-6)
    H_abs = H.abs().clamp(min=1e-9)
    H = H * (H_abs.clamp(max=4.0) / H_abs)

    I_hat = H * I
    R = M - I_hat
    R_pow = R.real.square() + R.imag.square()
    I_hat_pow = I_hat.real.square() + I_hat.imag.square()
    M_pow = M.real.square() + M.imag.square()

    # Measure instrumental cancellation in pure-inst frames (80th percentile dB reduction)
    e_m = M_pow.sum(dim=0)
    e_r = R_pow.sum(dim=0)
    e_i = I_hat_pow.sum(dim=0)
    active = e_i > (0.15 * torch.median(e_i).clamp(min=1e-9))
    if int(active.sum()) >= 16:
        ratio_db = 10.0 * torch.log10((e_m[active] + 1e-9) / (e_r[active] + 1e-9))
        cancel_p80_db = float(torch.quantile(ratio_db, 0.80).item())
    else:
        cancel_p80_db = 0.0

    # Soft Wiener mask crushes faint AAC/limiter ghosts in instrumental sections while keeping vocals intact
    W = R_pow / (R_pow + 0.06 * I_hat_pow + 1e-9)
    V = R * W
    y_voc_sub = torch.istft(V, n_fft=n_fft, hop_length=hop, window=win, length=n_mix).numpy().astype(np.float32, copy=False)

    # Only skip BS-Roformer when phase cancellation is studio-lossless (>= 26 dB);
    # for lossy MP4/AAC vs WAV (typically 10-22 dB), fuse BS-Roformer with the off-vocal gate
    # so our BS-Roformer-trained Stage-1 model never receives noisy AAC instrumental bleed!
    if cancel_p80_db >= 26.0:
        method = "offvocal_phase_cancel"
        y_voc_raw = y_voc_sub
        print(
            f"[OffVocal] Studio-clean phase cancellation in {time.time() - t0:.2f}s! "
            f"lag={lag_ms:+.1f}ms, corr={corr:+.3f}, cancel_p80={cancel_p80_db:.1f} dB (skipped BS-Roformer)"
        )
    else:
        method = "hybrid_bs_offvocal_gate"
        print(
            f"[OffVocal] Lossy/partial cancel (lag={lag_ms:+.1f}ms, corr={corr:+.3f}, cancel_p80={cancel_p80_db:.1f} dB < 26 dB) "
            f"-> running Hybrid BS-Roformer + Off-Vocal interlude gate for zero-bleed vocal stem..."
        )
        voc_p = ensure_vocal_stem_16k(mix_path, bs_cache_ogg)
        y_voc_bs = decode_audio_16k_raw(voc_p)
        if len(y_voc_bs) < n_mix:
            y_voc_bs = np.pad(y_voc_bs, (0, n_mix - len(y_voc_bs)))
        else:
            y_voc_bs = y_voc_bs[:n_mix]
        # Smooth frame-level vocal-activity gate: attenuate synth-lead bleed where mix == inst
        res_frac = (e_r / (e_m + 1e-9)).clamp(0.0, 1.0)
        gate_frames = ((res_frac - 0.04) / (0.14 - 0.04)).clamp(0.12, 1.0).numpy()
        frame_t = np.linspace(0.0, float(n_mix - 1), len(gate_frames), dtype=np.float32)
        sample_gate = np.interp(np.arange(n_mix, dtype=np.float32), frame_t, gate_frames).astype(np.float32)
        y_voc_raw = (y_voc_bs * sample_gate).astype(np.float32, copy=False)

    try:
        ffmpeg_bin = shutil.which("ffmpeg")
        pcm = np.clip(y_voc_raw, -0.99, 0.99).astype(np.float32, copy=False)
        if ffmpeg_bin:
            subprocess.run(
                [
                    ffmpeg_bin, "-y", "-v", "error",
                    "-f", "f32le", "-ar", str(V32_SR), "-ac", "1", "-i", "pipe:0",
                    "-c:a", "libvorbis", "-q:a", "3", str(offvoc_ogg),
                ],
                input=pcm.tobytes(),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
        else:
            sf.write(str(offvoc_ogg.with_suffix(".wav")), pcm, V32_SR, subtype="PCM_16")
    except Exception:
        pass

    y_voc_scaled = np.clip(y_voc_raw * scale, -1.5, 1.5).astype(np.float32, copy=False)
    return y_mix_scaled, y_voc_scaled, {
        "method": method,
        "lag_ms": round(lag_ms, 2),
        "corr": round(corr, 4),
        "cancel_p80_db": round(cancel_p80_db, 2),
    }


def ensure_vocal_stem_16k(audio_path: Path, cache_ogg: Path) -> Path:
    if cache_ogg.is_file() and cache_ogg.stat().st_size > 1024:
        print(f"[VocalStem] Reusing cached vocal stem: {cache_ogg}")
        return cache_ogg
    if not MUG_PYTHON.is_file():
        raise FileNotFoundError(f"mug-diffusion python not found: {MUG_PYTHON}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    cache_ogg.parent.mkdir(parents=True, exist_ok=True)
    bs_cache_file = Path.home() / ".cache" / "audio-separator-models" / "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    if not bs_cache_file.is_file():
        import urllib.request
        print(f"[VocalStem] First run: BS-Roformer weight not cached yet ({bs_cache_file}), checking GitHub connectivity...", flush=True)
        try:
            req = urllib.request.Request("https://github.com/", method="HEAD", headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=6):
                pass
        except Exception as net_exc:
            raise RuntimeError(
                "本地尚未缓存 BS-Roformer 人声分离权重，且当前无法直连 GitHub，继续下载将会卡死。\n"
                "请开启代理/加速器后重试，或手动下载 model_bs_roformer_ep_317_sdr_12.9755.ckpt 放入：\n"
                f"  {bs_cache_file.parent}\n"
                f"（网络连接错误：{net_exc}）"
            ) from net_exc
    print(f"[VocalStem] Running BS-Roformer on {audio_path.name} ...", flush=True)
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="diva_infer_voc_") as tmp_str:
        in_wav = Path(tmp_str) / "in_stereo.wav"
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(audio_path), "-ac", "2", "-ar", "44100", "-c:a", "pcm_s16le", str(in_wav)],
            check=True,
        )
        helper = (
            "import logging, pathlib, torch; "
            "from audio_separator.separator import Separator; "
            f"sep = Separator(log_level=logging.WARNING, model_file_dir=str(pathlib.Path.home()/'.cache'/'audio-separator-models'), "
            f"output_dir=r'{tmp_str}', output_format='WAV', output_single_stem='Vocals', use_autocast=torch.cuda.is_available()); "
            "sep.load_model('model_bs_roformer_ep_317_sdr_12.9755.ckpt'); "
            f"sep.separate(r'{in_wav}', custom_output_names={{'Vocals':'v_out','vocals':'v_out'}})"
        )
        res = subprocess.run([str(MUG_PYTHON), "-c", helper], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        in_wav.unlink(missing_ok=True)
        if res.returncode != 0:
            raise RuntimeError(f"BS-Roformer failed: {res.stderr.decode(errors='ignore')[-400:]}")
        wavs = [p for p in Path(tmp_str).glob("*.wav") if p.name != "in_stereo.wav"]
        if not wavs:
            raise FileNotFoundError("BS-Roformer produced no wav")
        subprocess.run(
            [ffmpeg_bin, "-y", "-v", "error", "-i", str(wavs[0]), "-ac", "1", "-ar", str(V32_SR), "-c:a", "libvorbis", "-q:a", "3", str(cache_ogg)],
            check=True,
        )
    print(f"[VocalStem] Separated in {time.time() - t0:.1f}s -> {cache_ogg}")
    return cache_ogg


def ensure_drum_stem_16k(audio_path: Path, cache_ogg: Path) -> Path:
    if cache_ogg.is_file() and cache_ogg.stat().st_size > 1024:
        print(f"[DrumStem]  Reusing cached drum stem: {cache_ogg}")
        return cache_ogg
    if not MUG_PYTHON.is_file():
        raise FileNotFoundError(f"mug-diffusion python not found: {MUG_PYTHON}")
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found on PATH")

    cache_ogg.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DrumStem]  Running Demucs htdemucs on {audio_path.name} ...")
    t0 = time.time()
    helper = "\n".join(
        [
            "import sys, shutil, subprocess, numpy as np, torch",
            "from demucs.pretrained import get_model",
            "from demucs.apply import apply_model",
            "audio_path, cache_ogg = sys.argv[1], sys.argv[2]",
            "ff = shutil.which('ffmpeg')",
            "dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')",
            "m = get_model('htdemucs').to(dev).eval()",
            "sr = int(m.samplerate)",
            "di = m.sources.index('drums')",
            "r = subprocess.run([ff, '-y', '-v', 'error', '-i', audio_path, '-ac', '2', '-ar', str(sr), '-f', 'f32le', '-'], stdout=subprocess.PIPE, check=True)",
            "a = np.frombuffer(r.stdout, dtype=np.float32)",
            "nf = len(a) // 2",
            "w = a[:nf * 2].reshape(nf, 2).T.copy()",
            "ref = w.mean(0)",
            "mu = float(ref.mean())",
            "sd = float(ref.std()) + 1e-8",
            "wt = torch.from_numpy((w - mu) / sd).unsqueeze(0).to(dev)",
            "ctx = torch.amp.autocast('cuda', enabled=(dev.type == 'cuda'))",
            "with torch.no_grad(), ctx:",
            "    s = apply_model(m, wt, shifts=0, split=True, overlap=0.25, progress=False)",
            "dm = (s[0, di].float().cpu().numpy() * sd + mu).mean(0).astype(np.float32)",
            "subprocess.run([ff, '-y', '-v', 'error', '-f', 'f32le', '-ar', str(sr), '-ac', '1', '-i', '-', '-ar', '16000', '-ac', '1', '-c:a', 'libvorbis', '-q:a', '3', cache_ogg], input=dm.tobytes(), check=True)",
        ]
    )
    res = subprocess.run(
        [str(MUG_PYTHON), "-c", helper, str(audio_path), str(cache_ogg)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if res.returncode != 0 or not cache_ogg.is_file():
        raise RuntimeError(f"Demucs drums failed: {res.stderr.decode(errors='ignore')[-400:]}")
    print(f"[DrumStem]  Separated in {time.time() - t0:.1f}s -> {cache_ogg}")
    return cache_ogg


def consensus_merge_candidates(
    candidates: list[list[RhythmHit]],
    tol_ms: int = 30,
    min_votes: int | None = None,
    *,
    y_voc: np.ndarray | None = None,
    voc_active_ref: float = 0.0,
    inst_min_votes: int | None = None,
) -> list[RhythmHit]:
    n_cand = len(candidates)
    if n_cand == 0:
        return []
    if n_cand == 1:
        return candidates[0]
    req_votes = min_votes if (min_votes is not None and min_votes >= 1) else (2 if n_cand >= 3 else 1)
    req_votes = min(req_votes, n_cand)
    # In pure-instrumental sections (no vocals), tighten 2-of-5 -> 3-of-5 to avoid splicing conflicting sub-beats!
    eff_inst_votes = min(n_cand, inst_min_votes if inst_min_votes is not None else (req_votes + 1 if n_cand >= 5 else req_votes))

    tagged: list[tuple[int, bool, int]] = []
    for cid, hits in enumerate(candidates):
        for h in hits:
            tagged.append((h.hit_ms, h.is_hold, cid))
    tagged.sort(key=lambda x: x[0])

    merged: list[RhythmHit] = []
    i = 0
    while i < len(tagged):
        cluster = [tagged[i]]
        cids = {tagged[i][2]}
        j = i + 1
        while j < len(tagged) and (tagged[j][0] - cluster[0][0]) <= tol_ms:
            if tagged[j][2] not in cids:
                cluster.append(tagged[j])
                cids.add(tagged[j][2])
            j += 1
        med_ms = int(round(float(np.median([x[0] for x in cluster]))))
        needed = req_votes
        if y_voc is not None and voc_active_ref > 1e-4 and eff_inst_votes > req_votes:
            c_idx = int(round(med_ms * V32_SR / 1000.0))
            lo = max(0, c_idx - int(0.15 * V32_SR))
            hi = min(len(y_voc), c_idx + int(0.15 * V32_SR))
            if hi > lo:
                local_voc = float(np.sqrt(np.mean(y_voc[lo:hi] ** 2) + 1e-12))
                if local_voc < 0.14 * voc_active_ref:
                    needed = eff_inst_votes
        if len(cids) >= needed:
            hold_votes = sum(1 for x in cluster if x[1])
            merged.append(RhythmHit(hit_ms=med_ms, is_hold=(hold_votes >= req_votes)))
        i = j
    return merged


def estimate_bpm_and_offset(hit_ms_list: list[int], bpm_hint: float = 0.0, offset_hint: float = 0.0) -> tuple[float, float, float]:
    """Estimate exact BPM and 1/16 phase offset from generated hits via circular coherence."""
    if len(hit_ms_list) < 24:
        return (bpm_hint if bpm_hint > 0 else 150.0), offset_hint, 0.0
    arr = np.asarray(hit_ms_list, dtype=np.float64)

    def eval_bpm(b: float) -> tuple[float, float]:
        step16 = 60000.0 / b / 4.0
        ang = (arr % step16) * (2.0 * np.pi / step16)
        z = np.mean(np.exp(1j * ang))
        coh = float(np.abs(z))
        phase = float((np.angle(z) / (2.0 * np.pi)) * step16) % step16
        return coh, phase

    if bpm_hint > 0:
        # Fine search +/- 1.5 BPM around hint
        cands = np.linspace(bpm_hint - 1.5, bpm_hint + 1.5, 61)
    else:
        # Coarse search 100..230 BPM (0.5 BPM step)
        cands = np.arange(100.0, 230.1, 0.5)

    best_bpm, best_coh, best_score, best_phase = 150.0, -1.0, -1.0, 0.0
    for b in cands:
        coh, ph = eval_bpm(float(b))
        # Slight preference for integer BPMs and standard DIVA tempo band [115, 210] on near-ties
        bonus = (0.012 if abs(b - round(b)) < 1e-6 else 0.0) + (0.008 if 115.0 <= b <= 210.0 else 0.0)
        score = coh + bonus
        if score > best_score:
            best_score = score
            best_coh = coh
            best_bpm = float(b)
            best_phase = ph

    # Refine +/- 0.5 BPM at 0.05 resolution using raw coherence
    for b in np.linspace(best_bpm - 0.5, best_bpm + 0.5, 21):
        coh, ph = eval_bpm(float(b))
        if coh > best_coh:
            best_coh, best_bpm, best_phase = coh, float(b), ph

    # Snap BPM to integer if within 0.08 BPM and coherence stays within 0.02
    if abs(best_bpm - round(best_bpm)) <= 0.08:
        icoh, iph = eval_bpm(round(best_bpm))
        if icoh >= best_coh - 0.02:
            best_bpm, best_coh, best_phase = float(round(best_bpm)), icoh, iph

    # Align effective offset near offset_hint (or first hit)
    step16 = 60000.0 / best_bpm / 4.0
    ref_off = offset_hint if offset_hint > 0 else float(hit_ms_list[0])
    rem = ((best_phase - ref_off + 0.5 * step16) % step16) - 0.5 * step16
    eff_off = ref_off + rem
    return best_bpm, eff_off, min(1.0, best_coh)


def apply_micro_snap(hits: list[RhythmHit], bpm: float, offset_ms: float, tol_ms: float = 12.0) -> tuple[list[RhythmHit], int]:
    """Gently snap hits within +/-tol_ms of the 1/16 beat grid (smooths voting jitter without pulling triplets)."""
    if tol_ms <= 0 or bpm <= 0:
        return hits, 0
    step16 = 60000.0 / bpm / 4.0
    snapped: list[RhythmHit] = []
    n_snapped = 0
    for h in hits:
        k = round((h.hit_ms - offset_ms) / step16)
        cand = offset_ms + k * step16
        if abs(cand - h.hit_ms) <= tol_ms:
            new_ms = max(0, int(round(cand)))
            if new_ms != h.hit_ms:
                n_snapped += 1
            snapped.append(RhythmHit(hit_ms=new_ms, is_hold=h.is_hold))
        else:
            snapped.append(h)
    return snapped, n_snapped


def format_bar_beat(hit_ms: int, bpm: float, offset_ms: float, meter: int = 4) -> str:
    beat_len = 60000.0 / bpm
    rel_beats = (hit_ms - offset_ms) / beat_len
    if rel_beats < 0:
        return f"Pre{rel_beats:+.2f}"
    rel_beats = round(rel_beats, 2)
    bar = int(rel_beats // meter) + 1
    beat = round(rel_beats - (bar - 1) * meter, 2) + 1.0
    return f"B{bar:03d}.{beat:04.2f}"


@torch.no_grad()
def generate_song_rhythm(
    model: DualStemV32,
    codec: RhythmV32Codec,
    y_mix: np.ndarray,
    y_voc: np.ndarray | None,
    y_drm: np.ndarray | None,
    *,
    diff: str,
    tier: str,
    density_nps: float | None,
    device: torch.device,
    temperature: float = 0.80,
    top_p: float = 0.90,
    lookback_frac: float = 0.20,
    intro_pad_s: float = 3.0,
    ensemble: int = 5,
    min_votes: int = 2,
    inst_min_votes: int | None = None,
    max_new_tokens: int = 480,
) -> list[RhythmHit]:
    pad_s = max(0.0, float(intro_pad_s))
    pad_samps = int(round(pad_s * V32_SR))
    pad_ms = pad_s * 1000.0

    # Prepend leading silence so song opening (0-6s) sits cleanly mid-window instead of pinned at t=0
    if pad_samps > 0:
        z = np.zeros(pad_samps, dtype=np.float32)
        ym = np.concatenate([z, y_mix])
        yv = np.concatenate([z, y_voc]) if y_voc is not None else None
        yd = np.concatenate([z, y_drm]) if y_drm is not None else None
    else:
        ym, yv, yd = y_mix, y_voc, y_drm

    orig_dur_s = len(y_mix) / float(V32_SR)
    total_dur_s = len(ym) / float(V32_SR)
    raw_hop_s = (V32_WIN_MS / 1000.0) * (1.0 - lookback_frac)
    hop_s = round(raw_hop_s * 100.0) / 100.0
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    density_bin = codec.nps_to_bin(density_nps) if density_nps is not None else DENSITY_AUTO_BIN

    # Compute typical active vocal loudness so pure-instrumental sections tighten 2/5 -> 3/5 consensus
    voc_active_ref = 0.0
    if yv is not None and len(yv) >= V32_SR:
        vhop = V32_SR // 10
        vnf = len(yv) // vhop
        vrms = np.sqrt(np.mean(yv[: vnf * vhop].reshape(vnf, vhop) ** 2, axis=1) + 1e-12)
        nz = vrms[vrms > 0.01]
        if len(nz) >= 5:
            voc_active_ref = float(np.percentile(nz, 70))

    all_hits_padded: list[RhythmHit] = []
    win_start_s = 0.0
    n_wins_est = max(1, int(np.ceil(max(0.0, total_dur_s - V32_WIN_MS / 1000.0) / hop_s)) + 1)

    # Adapt generation chunk batch size dynamically from ACTUAL free GPU VRAM before EVERY window
    # (so opening a browser video / game mid-song immediately steps down 5 -> 3 -> 1 without spilling
    # into 10x slower Windows WDDM shared system RAM or throwing CUDA OOM!).
    oom_batch_cap = 5

    def _pick_gen_batch(*, log_detail: bool = False) -> int:
        if device.type != "cuda":
            return 3
        try:
            free_b, total_b = torch.cuda.mem_get_info(device)
            free_gb = free_b / (1024.0 ** 3)
            total_gb = total_b / (1024.0 ** 3)
            if free_gb < 2.2:
                torch.cuda.empty_cache()
                free_b, total_b = torch.cuda.mem_get_info(device)
                free_gb = free_b / (1024.0 ** 3)
            if free_gb >= 4.0:
                b = 5
            elif free_gb >= 2.2:
                b = 3
            else:
                b = 1
            b = min(b, oom_batch_cap)
            if log_detail:
                if b == 1:
                    print(
                        f"[Stage-1] WARNING: Free VRAM is low ({free_gb:.2f}/{total_gb:.1f} GB — browser video/game using GPU?). "
                        f"Using batch=1 to avoid Windows shared-RAM slowdown / OOM!",
                        flush=True,
                    )
                print(
                    f"[Stage-1] Streaming {n_wins_est} windows | ensemble={ensemble} (batch={b}) | "
                    f"freeVRAM={free_gb:.2f}/{total_gb:.1f} GB",
                    flush=True,
                )
            return b
        except Exception:
            return min(3, oom_batch_cap)

    max_gen_batch = _pick_gen_batch(log_detail=True)

    win_idx = 0
    while win_start_s < total_dur_s - 0.5:
        t_win = time.time()
        win_idx += 1
        if win_idx > 1 and device.type == "cuda":
            new_batch = _pick_gen_batch(log_detail=False)
            if new_batch != max_gen_batch:
                print(
                    f"[Stage-1] Win {win_idx}: Free VRAM changed -> adjusting batch {max_gen_batch} -> {new_batch}",
                    flush=True,
                )
                max_gen_batch = new_batch
        win_start_ms = win_start_s * 1000.0
        st_samp = int(round(win_start_s * V32_SR))
        fm = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
        fv = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
        fd = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
        avail = min(len(ym) - st_samp, V32_WIN_SAMPLES)
        if avail > 0:
            fm[0, :avail] = ym[st_samp : st_samp + avail]
        if yv is not None and st_samp < len(yv):
            av_v = min(len(yv) - st_samp, V32_WIN_SAMPLES)
            fv[0, :av_v] = yv[st_samp : st_samp + av_v]
        if yd is not None and st_samp < len(yd):
            av_d = min(len(yd) - st_samp, V32_WIN_SAMPLES)
            fd[0, :av_d] = yd[st_samp : st_samp + av_d]

        prefix = codec.encode_prefix(
            diff=diff, tier=tier, density_bin=density_bin,
            song_dur_s=orig_dur_s, win_start_s=max(0.0, win_start_s - pad_s),
        )
        lb_end_ms = win_start_ms + V32_WIN_MS * lookback_frac
        if win_start_s > 0.0:
            lb_hits = [(h.hit_ms, 1 if h.is_hold else 0) for h in all_hits_padded if win_start_ms <= h.hit_ms < lb_end_ms]
            lb_ids = codec.encode_hits(lb_hits, win_start_ms)
            min_t_step = int(round((lb_end_ms - win_start_ms) / 10.0))
        else:
            lb_ids = []
            # Skip silent padding zone before song t=0
            min_t_step = max(0, int(round((pad_ms - 50.0) / 10.0))) if pad_ms > 50.0 else 0

        prompt = prefix + lb_ids
        fm_t = torch.from_numpy(fm).to(device)
        fv_t = torch.from_numpy(fv).to(device) if yv is not None else None
        fd_t = torch.from_numpy(fd).to(device) if yd is not None else None
        di_t = torch.tensor([prompt], dtype=torch.long, device=device)
        lp = LogitsProcessorList([RhythmGrammarLogitsProcessor(codec, len(prompt), min_t_step=min_t_step)])

        do_sample = temperature > 0.05
        n_ret = max(1, int(ensemble)) if do_sample else 1
        # Cap max_new_tokens proportionally to actual audio remaining in this window (prevents outro silence token-spam)
        rem_win_s = max(1.0, min(V32_WIN_MS / 1000.0, total_dur_s - win_start_s))
        win_max_tok = min(int(max_new_tokens), max(96, int(round(rem_win_s * 24.0))))
        cand_lists: list[list[RhythmHit]] = []
        max_gen_tok = 0
        cutoff_ms = lb_end_ms if win_start_s > 0.0 else pad_ms
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
            enc_out = model.encode_dual(fm_t, fv_t, fd_t)
            rem = n_ret
            while rem > 0:
                cur_b = min(max_gen_batch, rem)
                try:
                    out_ids = model.base.generate(
                        encoder_outputs=enc_out,
                        decoder_input_ids=di_t,
                        max_new_tokens=win_max_tok,
                        eos_token_id=codec.eos_id,
                        pad_token_id=codec.pad_id,
                        do_sample=do_sample,
                        temperature=temperature if do_sample else None,
                        top_p=top_p if do_sample else None,
                        num_return_sequences=cur_b,
                        logits_processor=lp,
                        use_cache=True,
                    )
                except RuntimeError as oom_exc:
                    if "out of memory" in str(oom_exc).lower() and cur_b > 1 and device.type == "cuda":
                        print(f"[Stage-1] CUDA OOM at batch={cur_b}, clearing cache and retrying with batch=1...", flush=True)
                        oom_batch_cap = 1
                        max_gen_batch = 1
                        torch.cuda.empty_cache()
                        continue
                    raise
                max_gen_tok = max(max_gen_tok, int(out_ids.shape[1] - len(prompt)))
                for b in range(out_ids.shape[0]):
                    gen_ids = out_ids[b].tolist()[len(prompt) :]
                    cand_lists.append(
                        [h for h in codec.decode_tokens(gen_ids, win_start_ms) if cutoff_ms <= h.hit_ms <= total_dur_s * 1000.0]
                    )
                del out_ids
                rem -= cur_b
        # Extra shifted opening pass (only for win_start_s == 0.0 when pad_s == 0):
        # Song opening (0-8s) suffers from cold-start empty lookback AND t=0 mel-encoder boundary.
        # Adding one +2.5s padded perspective gives 2x candidates & mid-window framing for +3s runtime!
        prev_n = len(all_hits_padded)
        if win_start_s == 0.0 and pad_s < 0.5 and do_sample and orig_dur_s >= 8.0:
            shift_s = 2.5
            shift_samps = int(round(shift_s * V32_SR))
            shift_ms = shift_s * 1000.0
            fm2 = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
            fv2 = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
            fd2 = np.zeros((1, V32_WIN_SAMPLES), dtype=np.float32)
            av2 = min(len(ym), V32_WIN_SAMPLES - shift_samps)
            if av2 > 0:
                fm2[0, shift_samps : shift_samps + av2] = ym[:av2]
            if yv is not None:
                av2_v = min(len(yv), V32_WIN_SAMPLES - shift_samps)
                if av2_v > 0:
                    fv2[0, shift_samps : shift_samps + av2_v] = yv[:av2_v]
            if yd is not None:
                av2_d = min(len(yd), V32_WIN_SAMPLES - shift_samps)
                if av2_d > 0:
                    fd2[0, shift_samps : shift_samps + av2_d] = yd[:av2_d]
            min_t2 = max(0, int(round((shift_ms - 50.0) / 10.0)))
            lp2 = LogitsProcessorList([RhythmGrammarLogitsProcessor(codec, len(prompt), min_t_step=min_t2)])
            fm2_t = torch.from_numpy(fm2).to(device)
            fv2_t = torch.from_numpy(fv2).to(device) if yv is not None else None
            fd2_t = torch.from_numpy(fd2).to(device) if yd is not None else None
            shifted_cands: list[list[RhythmHit]] = []
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                enc_out2 = model.encode_dual(fm2_t, fv2_t, fd2_t)
                rem2 = n_ret
                while rem2 > 0:
                    cur_b = min(max_gen_batch, rem2)
                    try:
                        out_ids2 = model.base.generate(
                            encoder_outputs=enc_out2,
                            decoder_input_ids=di_t,
                            max_new_tokens=max_new_tokens,
                            eos_token_id=codec.eos_id,
                            pad_token_id=codec.pad_id,
                            do_sample=True,
                            temperature=temperature,
                            top_p=top_p,
                            num_return_sequences=cur_b,
                            logits_processor=lp2,
                            use_cache=True,
                        )
                    except RuntimeError as oom_exc:
                        if "out of memory" in str(oom_exc).lower() and cur_b > 1 and device.type == "cuda":
                            print(f"[Stage-1] CUDA OOM (opening pass) at batch={cur_b}, retrying with batch=1...", flush=True)
                            oom_batch_cap = 1
                            max_gen_batch = 1
                            torch.cuda.empty_cache()
                            continue
                        raise
                    for b in range(out_ids2.shape[0]):
                        gen_ids2 = out_ids2[b].tolist()[len(prompt) :]
                        shifted_cands.append(
                            [
                                RhythmHit(hit_ms=max(0, int(round(h.hit_ms - shift_ms))), is_hold=h.is_hold)
                                for h in codec.decode_tokens(gen_ids2, 0.0)
                                if (shift_ms - 20.0) <= h.hit_ms <= (V32_WIN_MS - 150.0)
                            ]
                        )
                    del out_ids2
                    rem2 -= cur_b
            # Merge the opening [0, 12.5s) from BOTH perspectives (2*n_ret candidates, relaxed cold-start vote)
            # and keep [12.5s, 16.38s] from the standard full-coverage Window 0 candidates!
            split_ms = int(round(V32_WIN_MS - shift_ms - 1300.0))  # ~12,576 ms
            open_pool = [
                [h for h in cl if h.hit_ms < split_ms] for cl in (cand_lists + shifted_cands)
            ]
            tail_pool = [
                [h for h in cl if h.hit_ms >= split_ms] for cl in cand_lists
            ]
            # Opening vote threshold: e.g. 2/10 vocal & 3/10 inst (balanced) or 2/14 everywhere (high-recall)
            # Rescues cold-start opening drops without adding silence hallucinations!
            open_req = max(2, int(min_votes))
            open_inst_req = open_req if (inst_min_votes is not None and inst_min_votes <= min_votes) else (open_req + 1)
            all_hits_padded.extend(
                consensus_merge_candidates(
                    open_pool,
                    tol_ms=30,
                    min_votes=open_req,
                    y_voc=yv,
                    voc_active_ref=voc_active_ref,
                    inst_min_votes=open_inst_req,
                )
            )
            all_hits_padded.extend(
                consensus_merge_candidates(
                    tail_pool,
                    tol_ms=30,
                    min_votes=min_votes,
                    y_voc=yv,
                    voc_active_ref=voc_active_ref,
                    inst_min_votes=inst_min_votes,
                )
            )
        else:
            all_hits_padded.extend(
                consensus_merge_candidates(
                    cand_lists,
                    tol_ms=30,
                    min_votes=min_votes,
                    y_voc=yv,
                    voc_active_ref=voc_active_ref,
                    inst_min_votes=inst_min_votes,
                )
            )

        win_dt = time.time() - t_win
        win_added = len(all_hits_padded) - prev_n
        print(
            f"[Stage-1] W{win_idx:02d}/{n_wins_est:02d} ({win_start_s:5.1f}s) | {win_dt:4.1f}s | tok={max_gen_tok:3d} | +{win_added:2d} hits",
            flush=True,
        )
        if win_start_s + V32_WIN_MS / 1000.0 >= total_dur_s:
            break
        win_start_s += hop_s

    # Subtract intro_pad_ms back to original song timeline
    unpadded = [
        RhythmHit(hit_ms=max(0, int(round(h.hit_ms - pad_ms))), is_hold=h.is_hold)
        for h in all_hits_padded
        if h.hit_ms >= pad_ms - 20.0
    ]
    unpadded.sort(key=lambda h: h.hit_ms)
    dedup: list[RhythmHit] = []
    for h in unpadded:
        if dedup and (h.hit_ms - dedup[-1].hit_ms) < 40:
            continue
        dedup.append(h)
    # Trim leading/trailing silence AND decay-only ring-out tail hallucinations
    if len(y_mix) >= V32_SR // 4 and dedup:
        hop = V32_SR // 20  # 50ms frames
        nf = len(y_mix) // hop
        if nf >= 4:
            m_rms = np.sqrt(np.mean(y_mix[: nf * hop].reshape(nf, hop) ** 2, axis=1) + 1e-12)
            m_flux = np.maximum(0.0, np.diff(m_rms, prepend=m_rms[0]))
            active_ref = float(np.percentile(m_rms, 75))
            flux_ref = float(np.percentile(m_flux, 85))
            if active_ref > 1e-4:
                # Leading intro: gentle true-silence floor (-24 dB) so soft piano/vocal fade-in intros are NEVER clipped!
                thr_intro = max(0.006, 0.06 * active_ref)
                intro_idx = np.where(m_rms >= thr_intro)[0]
                # Trailing outro: stricter loudness + flux gate to eliminate decay-only ring-out tail hallucinations
                thr_low = max(0.008, 0.08 * active_ref)
                thr_body = max(0.025, 0.35 * active_ref)
                thr_flux = max(0.004, 0.25 * flux_ref)
                tail_mask = (m_rms >= thr_body) | ((m_rms >= thr_low) & (m_flux >= thr_flux))
                tail_idx = np.where(tail_mask)[0]
                if len(intro_idx) > 0 and len(tail_idx) > 0:
                    first_ms = max(0, int(intro_idx[0] * 50) - 150)
                    last_ms = int((tail_idx[-1] + 1) * 50) + 150
                    before_n = len(dedup)
                    dedup = [h for h in dedup if first_ms <= h.hit_ms <= last_ms]
                    if len(dedup) < before_n:
                        print(f"[SilenceGate] Trimmed {before_n - len(dedup)} out-of-music/ringout hits (active {first_ms/1000:.2f}s..{last_ms/1000:.2f}s)")
    return dedup


def rhythm_hits_to_diva_notes(
    hits: list[RhythmHit],
    *,
    bpm: float,
    offset_ms: float,
    flying_time_ms: int,
) -> tuple[list[osu_to_diva.DivaNote], dict[str, int | float]]:
    beat_len = 60000.0 / bpm
    stream_thresh = beat_len * 0.30
    phrase_break = beat_len * 1.75

    notes: list[osu_to_diva.DivaNote] = []
    color_idx = 0
    cur_lane = osu_to_diva.DIVA_COLOR_CYCLE[0]
    streak = 0
    cur_x, x_dir, y_idx = 120_000, 1, 0
    n_taps = n_holds = 0

    for idx, h in enumerate(hits):
        gap_prev = (h.hit_ms - hits[idx - 1].hit_ms) if idx > 0 else None
        gap_next = (hits[idx + 1].hit_ms - h.hit_ms) if idx + 1 < len(hits) else 1000

        if idx > 0:
            if gap_prev is not None and gap_prev >= phrase_break:
                y_idx = (y_idx + 1) % len(SERPENTINE_Y)
            else:
                nx = cur_x + x_dir * 32_000
                if nx > 376_000:
                    x_dir, y_idx, cur_x = -1, (y_idx + 1) % len(SERPENTINE_Y), 344_000
                elif nx < 104_000:
                    x_dir, y_idx, cur_x = 1, (y_idx + 1) % len(SERPENTINE_Y), 136_000
                else:
                    cur_x = nx

        if gap_prev is None or gap_prev >= phrase_break:
            color_idx = (color_idx + 1) % len(osu_to_diva.DIVA_COLOR_CYCLE)
            cur_lane = osu_to_diva.DIVA_COLOR_CYCLE[color_idx]
            streak = 0
        elif gap_prev <= stream_thresh:
            cur_lane = osu_to_diva.ALTERNATE_PAIR[cur_lane]
            streak = 0
        else:
            streak += 1
            if streak >= 3:
                color_idx = (color_idx + 1) % len(osu_to_diva.DIVA_COLOR_CYCLE)
                cur_lane = osu_to_diva.DIVA_COLOR_CYCLE[color_idx]
                streak = 0

        info = osu_to_diva.LANE_TO_DIVA[cur_lane]
        is_hold = h.is_hold and gap_next >= 250
        if is_hold:
            n_holds += 1
            btype = int(info["hold_type"])
            hold_dur = min(gap_next, int(round(beat_len * 2.0)))
            hold_end = h.hit_ms + hold_dur
        else:
            n_taps += 1
            btype = int(info["tap_type"])
            hold_dur = 0
            hold_end = None

        notes.append(
            osu_to_diva.DivaNote(
                hit_ms=h.hit_ms,
                hit_ticks=h.hit_ms * osu_to_diva.DSC_TICKS_PER_MS,
                spawn_ticks=max(0, (h.hit_ms - flying_time_ms) * osu_to_diva.DSC_TICKS_PER_MS),
                lane=cur_lane,
                orig_lane=cur_lane,
                button_type=btype,
                button_symbol=str(info["symbol"]),
                button_name=str(info["name"]),
                is_hold=is_hold,
                hold_end_ms=hold_end,
                hold_duration_ms=hold_dur,
                short_hold_degraded=False,
                chord_size=1,
                gap_prev_ms=gap_prev,
                stream_merged=False,
                quantize_delta_ms=0,
                phrase_tag="RHYTHM_TRI",
                bar_beat=format_bar_beat(h.hit_ms, bpm, offset_ms),
                pos_x=cur_x,
                pos_y=SERPENTINE_Y[y_idx],
                angle=osu_to_diva.DEFAULT_ANGLE,
                distance=osu_to_diva.DEFAULT_DISTANCE,
                amplitude=osu_to_diva.DEFAULT_AMPLITUDE,
                frequency=osu_to_diva.DEFAULT_FREQUENCY,
            )
        )

    stats = {
        "raw_notes": len(hits),
        "unique_hits": len(hits),
        "exported_notes": len(notes),
        "taps": n_taps,
        "chords": 0,
        "holds_kept": n_holds,
        "slides": 0,
        "quantized_notes": 0,
        "dropped_chord_notes": 0,
        "dropped_ghost_notes": 0,
        "dropped_dense_notes": 0,
        "stream_merged_notes": 0,
        "stream_groups": 0,
        "alternated_notes": 0,
        "short_holds_degraded": 0,
        "effective_min_gap_ms": 40,
        "effective_stream_threshold_ms": round(stream_thresh, 1),
        "grid_step_16th_ms": round(beat_len / 4.0, 2),
    }
    return notes, stats


def main() -> int:
    parser = argparse.ArgumentParser(description="Infer pure-rhythm DIVA .dsc with Tri-Stem Rhythm V32.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--vocal-path", type=Path, default=None, help="Optional pre-separated vocal stem")
    parser.add_argument("--drum-path", type=Path, default=None, help="Optional pre-separated drum stem")
    parser.add_argument("--no-vocals", action="store_true")
    parser.add_argument("--no-drums", action="store_true")
    parser.add_argument("--diff", choices=["hard", "extreme", "ex_extreme"], default="ex_extreme")
    parser.add_argument("--tier", choices=["T0", "T1"], default="T0")
    parser.add_argument("--density", type=str, default="auto", help="'auto' or target peak 2s NPS e.g. 8.0, 10.0")
    parser.add_argument("--bpm", type=float, default=0.0, help="Song BPM (0=auto detect from generated hits)")
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--intro-pad-s", type=float, default=3.0, help="Leading silence pad (sec) for stable song opening")
    parser.add_argument("--micro-snap-ms", type=float, default=12.0, help="Gentle 1/16 micro-snap tolerance (0=off)")
    parser.add_argument("--temperature", type=float, default=0.80)
    parser.add_argument("--top-p", type=float, default=0.90)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--flying-time-ms", type=int, default=0, help="Note flying time ms (0=auto 1 bar)")
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    t0 = time.time()
    audio_path = args.audio.resolve()
    stem_name = audio_path.stem[:36].strip() or "track"
    out_dir = (args.out_dir or (ROOT_DIR / "diva_v32" / "rhythm_out_v3" / stem_name)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    density_nps = None if args.density.lower() == "auto" else float(args.density)
    has_drum_adapter = (args.ckpt / "drum_adapter.pt").is_file()

    voc_path = None
    if not args.no_vocals:
        voc_path = args.vocal_path or ensure_vocal_stem_16k(audio_path, out_dir / f"{stem_name}_vocals_16k.ogg")
    drum_path = None
    if not args.no_drums and (has_drum_adapter or args.drum_path is not None):
        drum_path = args.drum_path or ensure_drum_stem_16k(audio_path, out_dir / f"{stem_name}_drums_16k.ogg")

    y_mix, y_voc, y_drm = decode_audio_triplet_16k(audio_path, voc_path, drum_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _tok, codec = DualStemV32.load_checkpoint(args.ckpt, device, local_files_only=True)
    model.eval()

    hits = generate_song_rhythm(
        model, codec, y_mix, y_voc, y_drm,
        diff=args.diff, tier=args.tier, density_nps=density_nps, device=device,
        temperature=args.temperature, top_p=args.top_p,
        intro_pad_s=args.intro_pad_s, ensemble=args.ensemble, min_votes=args.min_votes,
    )

    est_bpm, eff_off, coh = estimate_bpm_and_offset([h.hit_ms for h in hits], bpm_hint=args.bpm, offset_hint=args.offset)
    use_bpm = est_bpm
    use_off = eff_off if args.offset <= 0 else eff_off
    n_snapped = 0
    if args.micro_snap_ms > 0 and coh >= 0.70:
        hits, n_snapped = apply_micro_snap(hits, use_bpm, use_off, tol_ms=args.micro_snap_ms)

    flying_ms = args.flying_time_ms if args.flying_time_ms > 0 else max(800, min(1500, int(round((60000.0 / use_bpm) * 4.0))))

    diva_notes, stats = rhythm_hits_to_diva_notes(
        hits, bpm=use_bpm, offset_ms=use_off, flying_time_ms=flying_ms
    )
    stats["quantized_notes"] = n_snapped
    stats["detected_bpm"] = round(use_bpm, 2)
    stats["phase_coherence"] = round(coh, 3)
    stats["flying_time_ms"] = flying_ms

    beatmap = osu_to_diva.ParsedBeatmap(
        title=stem_name,
        artist="DIVA-Rhythm-Tri",
        creator="DIVA-Rhythm-Tri",
        version=f"TriRhythm-{args.diff}-{args.density}",
        circle_size=4.0,
        timing_points=[osu_to_diva.TimingPoint(offset_ms=use_off, beat_length_ms=60000.0 / use_bpm, meter=4)],
        notes=[],
        mode=1,
    )
    dsc_path = out_dir / f"{stem_name}_tri_{args.diff}_{args.density}.dsc"
    preview_path = out_dir / "timeline_preview.txt"
    osu_to_diva.write_dsc(diva_notes, beatmap, flying_ms, dsc_path)
    osu_to_diva.write_timeline_preview(
        diva_notes, beatmap, flying_ms, stats,
        {"no_chords": True, "chord_window": 15, "alternate_streams": True, "quantize": (n_snapped > 0), "subdivision": 4, "min_hold": 250},
        preview_path,
    )
    (out_dir / "chart_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== DIVA-Rhythm-Tri Done ({time.time() - t0:.1f}s on {device}) ===")
    print(f"BPM / Grid    : bpm={use_bpm:.2f} (coh={coh:.3f}) | flying={flying_ms}ms | micro_snapped={n_snapped}/{len(hits)}")
    print(f"Hits exported : {stats['exported_notes']} (tap={stats['taps']}, hold={stats['holds_kept']}, stems={'3(M+V+D)' if y_drm is not None else '2(M+V)'})")
    print(f"DSC output    : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    print(f"Preview       : {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
