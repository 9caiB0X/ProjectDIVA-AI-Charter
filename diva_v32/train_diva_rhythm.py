"""Train Dual-Stem (Full-Mix + BS-Roformer Vocals) Rhythm-Only DIVA-V32 v2 (Goal A).

Key v2 upgrades:
1. Relative-loudness preservation: scales BOTH mix and vocal stems by the SAME mix_peak factor
   (never peak-normalizes vocals independently -> smooth, physically accurate vocal<->instrumental switching!).
2. Extreme + ExExtreme focus (drops sparse Hard charts) + 1/16 high-speed burst oversampling (burst_focus_prob=0.35).
3. Peak 2-second local NPS conditioning (replaces 16s average NPS cap so fast 1/16 bursts are never suppressed).
4. Curated ~1,000-song T0+T1+T2 dataset (448 T0/T1 + top 550 high-burst T2) with 3-tier weighted sampling
   (0.45 / 0.20 / 0.35) to feed 216.5M unfrozen parameters without overfitting.
5. Deterministic, low-variance T0 validation reporting both overall Onset F1@40ms AND fast-burst Recall@40ms.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from transformers import LogitsProcessor, LogitsProcessorList

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "Mapperatorinator" / "osuT5"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from osuT5.model import Mapperatorinator
from osuT5.tokenizer import Tokenizer
from dual_stem_model import (
    DENSITY_AUTO_BIN,
    DualStemV32,
    LABEL_IGNORE_ID,
    RhythmV32Codec,
    V32_SR,
    V32_WIN_MS,
    V32_WIN_SAMPLES,
    collapse_notes_to_rhythm,
)

TIER_TO_IDX = {"T0": 0, "T1": 1, "T2": 2}


class RhythmGrammarLogitsProcessor(LogitsProcessor):
    """Batch-capable monotonic [TIME_SHIFT, TAP|HOLD]* + map_eos + eos grammar processor."""

    def __init__(self, codec: RhythmV32Codec, prompt_len: int, min_t_step: int = 0) -> None:
        self.c = codec
        self.prompt_len = prompt_len
        self.min_t_step = min_t_step

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        B = input_ids.shape[0]
        neg_inf = torch.finfo(scores.dtype).min
        mask = torch.full_like(scores, neg_inf)

        for b in range(B):
            seq = input_ids[b].tolist()
            gen = seq[self.prompt_len :]
            if gen and gen[-1] == self.c.map_eos:
                mask[b, self.c.eos_id] = scores[b, self.c.eos_id]
                continue
            if gen and gen[-1] == self.c.eos_id:
                mask[b, self.c.pad_id] = scores[b, self.c.pad_id]
                mask[b, self.c.eos_id] = scores[b, self.c.eos_id]
                continue

            phase = len(gen) % 2
            if phase == 0:
                last_t = self.min_t_step
                for tok_id in reversed(seq):
                    if self.c.t_start <= tok_id <= self.c.t_end:
                        # >= 30ms minimum separation (supports up to 1/32 at 180 BPM / 1/16 at 300 BPM)
                        last_t = max(last_t, (tok_id - self.c.t_start) + 3)
                        break
                if last_t <= self.c.t_end - self.c.t_start:
                    lo = self.c.t_start + last_t
                    mask[b, lo : self.c.t_end + 1] = scores[b, lo : self.c.t_end + 1]
                mask[b, self.c.map_eos] = scores[b, self.c.map_eos]
            else:
                mask[b, self.c.tap_id] = scores[b, self.c.tap_id]
                mask[b, self.c.hold_id] = scores[b, self.c.hold_id]
        return mask


def read_mono_16k_raw(path: Path) -> np.ndarray:
    y, _ = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    return y.astype(np.float32, copy=False)


def load_audio_triplet_16k(
    mix_path: Path, voc_path: Path | None, drum_path: Path | None = None
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Load mix, vocal, and drum stems scaled by the SAME mix_peak so relative dB ratios are 100% preserved."""
    y_mix = read_mono_16k_raw(mix_path)
    mix_peak = float(np.max(np.abs(y_mix))) if len(y_mix) else 0.0
    scale = (1.0 / mix_peak) if mix_peak > 1e-6 else 1.0
    y_mix = y_mix * scale
    y_voc = np.clip(read_mono_16k_raw(voc_path) * scale, -1.5, 1.5) if voc_path is not None else None
    y_drm = np.clip(read_mono_16k_raw(drum_path) * scale, -1.5, 1.5) if drum_path is not None else None
    return y_mix, y_voc, y_drm


def find_burst_centers_s(rh: np.ndarray, max_dt_ms: int = 105, min_streak: int = 3) -> list[float]:
    """Find timestamps (sec) of fast 1/16 bursts (consecutive dt <= 105ms with length >= 3)."""
    if len(rh) < min_streak + 1:
        return []
    ts = rh[:, 0]
    dts = np.diff(ts)
    centers: list[float] = []
    cur_start = -1
    cur_len = 0
    for i, d in enumerate(dts):
        if d <= max_dt_ms:
            if cur_len == 0:
                cur_start = i
            cur_len += 1
        else:
            if cur_len >= min_streak:
                mid = cur_start + cur_len // 2
                centers.append(float(ts[mid]) / 1000.0)
            cur_len = 0
    if cur_len >= min_streak:
        mid = cur_start + cur_len // 2
        centers.append(float(ts[mid]) / 1000.0)
    return centers


def peak_2s_nps(sub_ms: np.ndarray) -> float:
    """Maximum note density in any 2.0-second sliding sub-window (captures burst intensity without capping streams)."""
    n = len(sub_ms)
    if n == 0:
        return 0.0
    best = 1
    j = 0
    for i in range(n):
        while j < n and (sub_ms[j] - sub_ms[i]) <= 2000:
            j += 1
        if j - i > best:
            best = j - i
    return best / 2.0


def split_songs_deterministic(
    songs: list[dict[str, Any]],
    *,
    val_ratio: float,
    seed: int,
    val_split_file: Path | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if val_split_file is not None and val_split_file.is_file():
        val_keys = set(json.loads(val_split_file.read_text(encoding="utf-8")))
        val_songs = [s for s in songs if s["song_key"] in val_keys]
        train_songs = [s for s in songs if s["song_key"] not in val_keys]
        if val_songs and train_songs:
            return train_songs, val_songs

    scored = []
    for s in songs:
        h = hashlib.md5(f"{seed}:{s['song_key']}".encode("utf-8")).digest()
        u = int.from_bytes(h[:4], "big") / 4294967296.0
        scored.append((u, s))
    val_songs = [s for u, s in scored if u < val_ratio]
    train_songs = [s for u, s in scored if u >= val_ratio]
    if len(val_songs) < 2 and len(songs) > 2:
        scored.sort(key=lambda x: x[0])
        n_val = max(2, int(round(len(songs) * val_ratio)))
        val_songs = [s for _, s in scored[:n_val]]
        train_songs = [s for _, s in scored[n_val:]]
    return train_songs, val_songs


def compute_onset_and_burst_metrics(
    pred_ms: list[int], gt_ms: list[int], tol_ms: int = 40
) -> tuple[float, float, float, float]:
    """Return (precision, recall, f1, burst_recall) where burst hits have neighbor dt <= 110ms."""
    if not pred_ms and not gt_ms:
        return 1.0, 1.0, 1.0, float("nan")
    if not pred_ms or not gt_ms:
        return 0.0, 0.0, 0.0, 0.0
    gt = np.sort(np.asarray(gt_ms, dtype=np.int64))
    is_burst = np.zeros(len(gt), dtype=bool)
    if len(gt) >= 2:
        dts = np.diff(gt)
        is_burst[:-1] |= dts <= 110
        is_burst[1:] |= dts <= 110

    used = np.zeros(len(gt), dtype=bool)
    tp = 0
    for p in sorted(pred_ms):
        lo = int(np.searchsorted(gt, p - tol_ms, side="left"))
        hi = int(np.searchsorted(gt, p + tol_ms, side="right"))
        best_j, best_d = -1, tol_ms + 1
        for j in range(lo, hi):
            if not used[j]:
                d = abs(int(gt[j]) - p)
                if d < best_d:
                    best_d, best_j = d, j
        if best_j >= 0:
            used[best_j] = True
            tp += 1

    p = tp / len(pred_ms)
    r = tp / len(gt_ms)
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    n_burst = int(is_burst.sum())
    burst_rec = float((used & is_burst).sum() / n_burst) if n_burst >= 3 else float("nan")
    return p, r, f1, burst_rec


class DualStemRhythmDataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        songs: list[dict[str, Any]],
        codec: RhythmV32Codec,
        *,
        allowed_diffs: tuple[str, ...] = ("extreme", "ex_extreme"),
        samples_per_chart: int = 8,
        max_tgt_len: int = 520,
        lookback_frac: float = 0.20,
        lookback_prob: float = 0.50,
        burst_focus_prob: float = 0.35,
        intro_focus_prob: float = 0.15,
        use_drums: bool = False,
        augment: bool = True,
        preload_ram: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.codec = codec
        self.samples_per_chart = samples_per_chart if augment else 1
        self.max_tgt_len = max_tgt_len
        self.lookback_frac = lookback_frac
        self.lookback_prob = lookback_prob
        self.burst_focus_prob = burst_focus_prob
        self.intro_focus_prob = intro_focus_prob
        self.use_drums = use_drums
        self.augment = augment

        self.mix_paths: dict[str, Path] = {}
        self.voc_paths: dict[str, Path | None] = {}
        self.drm_paths: dict[str, Path | None] = {}
        self.mix_cache: dict[str, np.ndarray] = {}
        self.voc_cache: dict[str, np.ndarray] = {}
        self.drm_cache: dict[str, np.ndarray] = {}
        # (song_key, tier, diff, dur_s, rhythm_hits[N, 2], burst_centers_s)
        self.items: list[tuple[str, str, str, float, np.ndarray, list[float]]] = []

        allow_d = set(allowed_diffs)
        for s in songs:
            sk = s["song_key"]
            mp = data_dir / s["audio_file"]
            vp = data_dir / "vocals_16k" / f"{sk}.ogg"
            vp_ok = vp if (vp.is_file() and vp.stat().st_size > 1024) else None
            dp = data_dir / "drums_16k" / f"{sk}.ogg"
            dp_ok = dp if (use_drums and dp.is_file() and dp.stat().st_size > 1024) else None
            charts_added = 0
            tier = str(s.get("tier", "T0"))
            dur_s = float(s["duration_s"])
            for ch in s["charts"]:
                diff = str(ch["diff"])
                if diff not in allow_d:
                    continue
                raw = np.asarray(ch["notes"], dtype=np.int32)
                rh = collapse_notes_to_rhythm(raw)
                if len(rh) < 30:
                    continue
                b_centers = find_burst_centers_s(rh)
                self.items.append((sk, tier, diff, dur_s, rh, b_centers))
                charts_added += 1

            if charts_added > 0:
                self.mix_paths[sk] = mp
                self.voc_paths[sk] = vp_ok
                self.drm_paths[sk] = dp_ok
                if preload_ram:
                    ym, yv, yd = load_audio_triplet_16k(mp, vp_ok, dp_ok)
                    self.mix_cache[sk] = np.clip(ym * 24000.0, -32768, 32767).astype(np.int16)
                    if yv is not None:
                        self.voc_cache[sk] = np.clip(yv * 24000.0, -32768, 32767).astype(np.int16)
                    if yd is not None:
                        self.drm_cache[sk] = np.clip(yd * 24000.0, -32768, 32767).astype(np.int16)

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def sample_weights(self, tier_probs: tuple[float, float, float]) -> np.ndarray:
        tiers = np.array([TIER_TO_IDX.get(it[1], 2) for it in self.items], dtype=np.int64)
        counts = np.bincount(tiers, minlength=3).astype(np.float64)
        probs = np.where(counts > 0, np.array(tier_probs, dtype=np.float64), 0.0)
        probs = probs / max(probs.sum(), 1e-12)
        per_item = probs[tiers] / np.maximum(counts[tiers], 1.0)
        return np.tile(per_item, self.samples_per_chart)

    def _slice_triplet(self, sk: str, st_samp: int, lead_pad_samps: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Slice (mix, vocal, drum). Supports optional leading silence padding (negative win_start_s for intro training!)."""
        f_mix = np.zeros(V32_WIN_SAMPLES, dtype=np.float32)
        f_voc = np.zeros(V32_WIN_SAMPLES, dtype=np.float32)
        f_drm = np.zeros(V32_WIN_SAMPLES, dtype=np.float32)
        dst0 = max(0, lead_pad_samps)
        src0 = max(0, st_samp)
        max_len = V32_WIN_SAMPLES - dst0
        if max_len <= 0:
            return f_mix, f_voc, f_drm

        if sk in self.mix_cache:
            am = self.mix_cache[sk]
            if src0 < len(am):
                av = min(len(am) - src0, max_len)
                f_mix[dst0 : dst0 + av] = am[src0 : src0 + av].astype(np.float32) * (1.0 / 24000.0)
            if sk in self.voc_cache:
                av_arr = self.voc_cache[sk]
                if src0 < len(av_arr):
                    av = min(len(av_arr) - src0, max_len)
                    f_voc[dst0 : dst0 + av] = av_arr[src0 : src0 + av].astype(np.float32) * (1.0 / 24000.0)
            if sk in self.drm_cache:
                ad_arr = self.drm_cache[sk]
                if src0 < len(ad_arr):
                    av = min(len(ad_arr) - src0, max_len)
                    f_drm[dst0 : dst0 + av] = ad_arr[src0 : src0 + av].astype(np.float32) * (1.0 / 24000.0)
            return f_mix, f_voc, f_drm

        ym, yv, yd = load_audio_triplet_16k(self.mix_paths[sk], self.voc_paths[sk], self.drm_paths[sk])
        if src0 < len(ym):
            av = min(len(ym) - src0, max_len)
            f_mix[dst0 : dst0 + av] = ym[src0 : src0 + av]
        if yv is not None and src0 < len(yv):
            av = min(len(yv) - src0, max_len)
            f_voc[dst0 : dst0 + av] = yv[src0 : src0 + av]
        if yd is not None and src0 < len(yd):
            av = min(len(yd) - src0, max_len)
            f_drm[dst0 : dst0 + av] = yd[src0 : src0 + av]
        return f_mix, f_voc, f_drm

    def slice_window(
        self,
        sk: str,
        tier: str,
        diff: str,
        dur_s: float,
        rh: np.ndarray,
        win_start_s: float,
        use_lookback: bool,
        *,
        force_auto_density: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[int], list[int], list[int]]:
        lead_pad_samps = int(round(-win_start_s * V32_SR)) if win_start_s < 0.0 else 0
        st_samp = 0 if win_start_s < 0.0 else int(round(win_start_s * V32_SR))
        f_mix, f_voc, f_drm = self._slice_triplet(sk, st_samp, lead_pad_samps=lead_pad_samps)

        if self.augment:
            g_both = random.uniform(0.85, 1.15)
            f_mix *= g_both
            if random.random() < 0.08:
                f_voc.fill(0.0)
            else:
                f_voc *= g_both * random.uniform(0.85, 1.15)
            if self.use_drums:
                if random.random() < 0.08:
                    f_drm.fill(0.0)
                else:
                    f_drm *= g_both * random.uniform(0.85, 1.15)

        win_start_ms = win_start_s * 1000.0
        win_end_ms = win_start_ms + V32_WIN_MS - 5.0
        lo = int(np.searchsorted(rh[:, 0], max(0.0, win_start_ms), side="left"))
        hi = int(np.searchsorted(rh[:, 0], win_end_ms, side="right"))
        sub = rh[lo:hi]

        p_nps = peak_2s_nps(sub[:, 0]) if len(sub) else 0.0
        if force_auto_density or (self.augment and random.random() < 0.30):
            density_bin = DENSITY_AUTO_BIN
        else:
            density_bin = self.codec.nps_to_bin(min(10.0, p_nps))

        prefix = self.codec.encode_prefix(
            diff=diff, tier=tier, density_bin=density_bin, song_dur_s=dur_s, win_start_s=max(0.0, win_start_s)
        )
        lb_cutoff_ms = win_start_ms + (V32_WIN_MS * self.lookback_frac if use_lookback else -1.0)
        lb_hits = [(int(r[0]), int(r[1])) for r in sub if r[0] < lb_cutoff_ms]
        tgt_hits = [(int(r[0]), int(r[1])) for r in sub if r[0] >= lb_cutoff_ms]

        lb_ids = self.codec.encode_hits(lb_hits, win_start_ms)
        tgt_ids = self.codec.encode_hits(tgt_hits, win_start_ms)

        full_seq = prefix + lb_ids + tgt_ids + [self.codec.map_eos, self.codec.eos_id]
        if len(full_seq) > self.max_tgt_len + 1:
            full_seq = full_seq[: self.max_tgt_len] + [self.codec.eos_id]

        dec_in = full_seq[:-1]
        labels = list(full_seq[1:])
        n_masked = max(0, len(prefix) - 1 + len(lb_ids))
        for i in range(min(n_masked, len(labels))):
            labels[i] = LABEL_IGNORE_ID

        gt_ms = [h[0] for h in tgt_hits]
        return f_mix, f_voc, f_drm, dec_in, labels, gt_ms

    def __getitem__(self, idx: int):
        sk, tier, diff, dur_s, rh, b_centers = self.items[idx % len(self.items)]
        win_s = V32_WIN_MS / 1000.0
        max_start = max(0.0, dur_s - win_s)
        if self.augment:
            r_mode = random.random()
            if r_mode < self.intro_focus_prob:
                # Cold-start opening training (with 0s..3s leading silence pad matching inference --intro-pad-s!)
                win_start_s = random.choice([0.0, -3.0, random.uniform(-3.0, 0.5)])
                use_lb = False
            elif b_centers and r_mode < (self.intro_focus_prob + self.burst_focus_prob):
                bc = random.choice(b_centers)
                offset_in_win = random.uniform(win_s * 0.25, win_s * 0.80)
                win_start_s = max(0.0, min(max_start, bc - offset_in_win))
                use_lb = (win_start_s > 2.0) and (random.random() < self.lookback_prob)
            else:
                win_start_s = random.uniform(0.0, max_start) if max_start > 0 else 0.0
                use_lb = (win_start_s > 2.0) and (random.random() < self.lookback_prob)
        else:
            win_start_s = max_start * 0.5
            use_lb = False
        f_mix, f_voc, f_drm, dec_in, labels, _ = self.slice_window(sk, tier, diff, dur_s, rh, win_start_s, use_lb)
        return f_mix, f_voc, f_drm, dec_in, labels


def make_collate(pad_id: int):
    def collate(batch):
        f_mix = torch.from_numpy(np.stack([b[0] for b in batch], axis=0))
        f_voc = torch.from_numpy(np.stack([b[1] for b in batch], axis=0))
        f_drm = torch.from_numpy(np.stack([b[2] for b in batch], axis=0))
        max_len = max(len(b[3]) for b in batch)
        B = len(batch)
        dec_in = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        labels = torch.full((B, max_len), LABEL_IGNORE_ID, dtype=torch.long)
        for i, (_, _, _, di, lb) in enumerate(batch):
            L = len(di)
            dec_in[i, :L] = torch.tensor(di, dtype=torch.long)
            attn_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lb, dtype=torch.long)
        return f_mix, f_voc, f_drm, dec_in, attn_mask, labels
    return collate


@torch.no_grad()
def evaluate_t0_val(
    model: DualStemV32,
    val_ds: DualStemRhythmDataset,
    device: torch.device,
    *,
    batch_size: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    gen_windows: int = 32,
) -> dict[str, float]:
    """Deterministic T0 validation: val_loss + overall Onset F1@40ms + fast-burst Recall@40ms."""
    model.eval()
    collate = make_collate(val_ds.codec.pad_id)

    samples = []
    gen_items = []
    for sk, tier, diff, dur_s, rh, _ in val_ds.items:
        max_start = max(0.0, dur_s - V32_WIN_MS / 1000.0)
        for frac in (0.0, 0.50, 0.78):
            st = -3.0 if frac == 0.0 else max_start * frac
            f_mix, f_voc, f_drm, dec_in, labels, gt_ms = val_ds.slice_window(
                sk, "T0", diff, dur_s, rh, st, use_lookback=(frac > 0.25), force_auto_density=True
            )
            samples.append((f_mix, f_voc, f_drm, dec_in, labels))
            if frac in (0.50, 0.78) and len(gt_ms) >= 15:
                gen_items.append((sk, diff, dur_s, rh, st))

    total_loss = 0.0
    total_toks = 0
    for i in range(0, len(samples), batch_size):
        f_mix, f_voc, f_drm, dec_in, attn_mask, labels = collate(samples[i : i + batch_size])
        f_mix = f_mix.to(device, non_blocking=True)
        f_voc = f_voc.to(device, non_blocking=True)
        f_drm_t = f_drm.to(device, non_blocking=True) if val_ds.use_drums else None
        dec_in = dec_in.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        n_tok = int((labels != LABEL_IGNORE_ID).sum().item())
        if n_tok == 0:
            continue
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            _, loss = model(f_mix, f_voc, dec_in, attn_mask, labels=labels, frames_drum=f_drm_t)
        total_loss += float(loss.item()) * n_tok
        total_toks += n_tok
    val_loss = total_loss / max(1, total_toks)

    # Save & fix RNG state so generation eval is reproducible across epochs
    rng_state = torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(1234)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(1234)

    prev_cache = getattr(model.base.transformer.config, "use_cache", True)
    model.base.transformer.config.use_cache = True
    precs, recs, f1s, b_recs = [], [], [], []
    codec = val_ds.codec
    for sk, diff, dur_s, rh, st_s in gen_items[:gen_windows]:
        f_mix, f_voc, f_drm, _, _, gt_ms = val_ds.slice_window(
            sk, "T0", diff, dur_s, rh, st_s, use_lookback=True, force_auto_density=True
        )
        win_start_ms = st_s * 1000.0
        lb_cutoff_ms = win_start_ms + V32_WIN_MS * val_ds.lookback_frac
        lo = int(np.searchsorted(rh[:, 0], win_start_ms, side="left"))
        hi = int(np.searchsorted(rh[:, 0], win_start_ms + V32_WIN_MS - 5.0, side="right"))
        sub = rh[lo:hi]
        prefix = codec.encode_prefix(
            diff=diff, tier="T0", density_bin=DENSITY_AUTO_BIN, song_dur_s=dur_s, win_start_s=st_s
        )
        lb_hits = [(int(r[0]), int(r[1])) for r in sub if r[0] < lb_cutoff_ms]
        prompt = prefix + codec.encode_hits(lb_hits, win_start_ms)
        min_t_step = int(round((lb_cutoff_ms - win_start_ms) / 10.0))

        fm_t = torch.from_numpy(f_mix[None, :]).to(device)
        fv_t = torch.from_numpy(f_voc[None, :]).to(device)
        fd_t = torch.from_numpy(f_drm[None, :]).to(device) if val_ds.use_drums else None
        di_t = torch.tensor([prompt], dtype=torch.long, device=device)
        lp = LogitsProcessorList([RhythmGrammarLogitsProcessor(codec, len(prompt), min_t_step=min_t_step)])

        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            enc_out = model.encode_dual(fm_t, fv_t, fd_t)
            out_ids = model.base.generate(
                encoder_outputs=enc_out,
                decoder_input_ids=di_t,
                max_new_tokens=420,
                eos_token_id=codec.eos_id,
                pad_token_id=codec.pad_id,
                do_sample=True,
                temperature=0.80,
                top_p=0.90,
                logits_processor=lp,
                use_cache=True,
            )
        gen_hits = codec.decode_tokens(out_ids[0].tolist()[len(prompt) :], win_start_ms)
        pred_ms = [h.hit_ms for h in gen_hits if h.hit_ms >= lb_cutoff_ms]
        pr, rc, f1, br = compute_onset_and_burst_metrics(pred_ms, gt_ms, tol_ms=40)
        precs.append(pr)
        recs.append(rc)
        f1s.append(f1)
        if not math.isnan(br):
            b_recs.append(br)

    model.base.transformer.config.use_cache = prev_cache
    torch.set_rng_state(rng_state)
    if cuda_rng is not None:
        torch.cuda.set_rng_state(cuda_rng, device)

    return {
        "val_loss": val_loss,
        "gen_prec": float(np.mean(precs)) if precs else 0.0,
        "gen_rec": float(np.mean(recs)) if recs else 0.0,
        "gen_f1": float(np.mean(f1s)) if f1s else 0.0,
        "burst_rec": float(np.mean(b_recs)) if b_recs else 0.0,
        "gen_n": len(f1s),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Dual-Stem Rhythm-Only DIVA-V32 v2 (Goal A).")
    parser.add_argument("--data-dir", type=Path, default=Path(r"./data/diva_v32_pack"))
    parser.add_argument("--base-model", type=str, default="OliBomby/Mapperatorinator-v32")
    parser.add_argument("--out-dir", type=Path, default=Path("diva_v32/checkpoints/rhythm_dual_v2"))
    parser.add_argument("--tiers", nargs="+", default=["T0", "T1", "T2"])
    parser.add_argument("--diffs", nargs="+", default=["extreme", "ex_extreme"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-acc", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.25)
    parser.add_argument("--adapter-lr-mult", type=float, default=3.0)
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument("--tier-probs", type=str, default="0.45,0.20,0.35")
    parser.add_argument("--samples-per-chart", type=int, default=6)
    parser.add_argument("--burst-focus-prob", type=float, default=0.35)
    parser.add_argument("--intro-focus-prob", type=float, default=0.15)
    parser.add_argument("--use-drums", action="store_true", help="Enable 3rd stem (Demucs drums_16k) fusion")
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--val-split-file", type=Path, default=None)
    parser.add_argument("--grad-ckpt", action="store_true")
    parser.add_argument("--preload-ram", action="store_true")
    parser.add_argument("--gen-val-windows", type=int, default=32)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--max-songs", type=int, default=0)
    parser.add_argument("--max-steps-per-epoch", type=int, default=0)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Rhythm-v2] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) dtype={amp_dtype}")

    tok = Tokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    codec = RhythmV32Codec(tok)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    allow = {t.upper() for t in args.tiers}
    songs = [
        s for s in manifest["songs"]
        if str(s.get("tier", "")).upper() in allow
        and (args.data_dir / "vocals_16k" / f"{s['song_key']}.ogg").is_file()
        and (args.data_dir / "vocals_16k" / f"{s['song_key']}.ogg").stat().st_size > 1024
        and (
            not args.use_drums
            or (
                (args.data_dir / "drums_16k" / f"{s['song_key']}.ogg").is_file()
                and (args.data_dir / "drums_16k" / f"{s['song_key']}.ogg").stat().st_size > 1024
            )
        )
    ]
    if args.max_songs > 0:
        songs = songs[: args.max_songs]

    tier_counts = {t: sum(1 for s in songs if s.get("tier") == t) for t in ("T0", "T1", "T2")}
    print(f"[Rhythm-v2] Songs with BS-Roformer vocals: {len(songs)} ({tier_counts}), diffs={args.diffs}")

    train_songs, val_songs = split_songs_deterministic(
        songs, val_ratio=args.val_ratio, seed=args.seed, val_split_file=args.val_split_file
    )
    t0_val_songs = [s for s in val_songs if str(s.get("tier", "")).upper() == "T0"] or val_songs
    print(f"[Rhythm-v2] Split: {len(train_songs)} train / {len(val_songs)} val (T0 val={len(t0_val_songs)})")

    train_ds = DualStemRhythmDataset(
        args.data_dir, train_songs, codec,
        allowed_diffs=tuple(args.diffs),
        samples_per_chart=args.samples_per_chart,
        burst_focus_prob=args.burst_focus_prob,
        intro_focus_prob=args.intro_focus_prob,
        use_drums=args.use_drums,
        augment=True,
        preload_ram=args.preload_ram,
    )
    val_ds = DualStemRhythmDataset(
        args.data_dir, t0_val_songs, codec,
        allowed_diffs=tuple(args.diffs),
        samples_per_chart=1,
        use_drums=args.use_drums,
        augment=False,
        preload_ram=args.preload_ram,
    )
    print(f"[Rhythm-v3] Charts: {len(train_ds.items)} train / {len(val_ds.items)} T0 val | "
          f"burst_focus={args.burst_focus_prob} intro_focus={args.intro_focus_prob} use_drums={args.use_drums}")

    collate = make_collate(codec.pad_id)
    tp = tuple(float(x) for x in args.tier_probs.split(","))
    weights = train_ds.sample_weights(tp)
    sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(train_ds), replacement=True)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, sampler=sampler,
        num_workers=0, pin_memory=True, drop_last=True, collate_fn=collate,
    )

    print(f"[Rhythm-v2] Loading pretrained {args.base_model} ...")
    base = Mapperatorinator.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    if args.grad_ckpt:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(base.transformer, "config"):
            base.transformer.config.use_cache = False
    model = DualStemV32(base, codec, time_weight=2.0).to(device)
    for fname, mod in (("vocal_adapter.pt", model.vocal_adapter), ("drum_adapter.pt", model.drum_adapter)):
        ap = Path(args.base_model) / fname
        if ap.is_file():
            try:
                sd = torch.load(ap, map_location=device, weights_only=True)
            except TypeError:
                sd = torch.load(ap, map_location=device)
            mod.load_state_dict(sd)
            print(f"[Rhythm-v3] Resumed {fname} from {ap}")

    if args.freeze_encoder:
        for name, p in model.base.named_parameters():
            if ".encoder." in name:
                p.requires_grad = False

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[Rhythm-v3] Params: {n_train / 1e6:.1f}M trainable / {n_total / 1e6:.1f}M total "
          f"(grad_ckpt={args.grad_ckpt}, freeze_encoder={args.freeze_encoder})")

    enc_params, dec_params, adp_params = [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("vocal_adapter.") or name.startswith("drum_adapter."):
            adp_params.append(p)
        elif ".encoder." in name:
            enc_params.append(p)
        else:
            dec_params.append(p)
    groups = []
    if enc_params:
        groups.append({"params": enc_params, "lr": args.lr * args.encoder_lr_mult})
    groups.append({"params": dec_params, "lr": args.lr})
    groups.append({"params": adp_params, "lr": args.lr * args.adapter_lr_mult})
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_acc)
    if args.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_opt_steps * 0.06)

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / max(1, warmup_steps)
        prog = float(step - warmup_steps) / max(1, total_opt_steps - warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    use_scaler = (device.type == "cuda" and amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "val_song_keys.json").write_text(
        json.dumps([s["song_key"] for s in val_songs], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    history_path = args.out_dir / "train_history.jsonl"

    best_score = -1e9
    no_improve = 0

    # Evaluate exact Epoch-0 baseline on the same val_ds (true apples-to-apples floor protection!)
    if Path(args.base_model).is_dir():
        base_m = evaluate_t0_val(
            model, val_ds, device, batch_size=args.batch_size, dtype=amp_dtype, gen_windows=args.gen_val_windows
        )
        base_sel = base_m["gen_f1"] + 0.20 * base_m["burst_rec"] - 0.05 * base_m["val_loss"]
        best_score = base_sel
        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": 0, "train_loss": 0.0, "sel_score": base_sel, **base_m}) + "\n")
        print(
            f"Epoch 00/{args.epochs} (BASE) | T0_val_loss={base_m['val_loss']:.4f} | "
            f"T0_Gen_F1@40ms={base_m['gen_f1']*100:.2f}% (P={base_m['gen_prec']*100:.1f} R={base_m['gen_rec']*100:.1f}) | "
            f"Burst_Rec={base_m['burst_rec']*100:.1f}% | sel={base_sel:.4f} [FLOOR]",
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0
        opt_steps = 0

        for b_idx, (f_mix, f_voc, f_drm, dec_in, attn_mask, labels) in enumerate(train_loader, start=1):
            f_mix = f_mix.to(device, non_blocking=True)
            f_voc = f_voc.to(device, non_blocking=True)
            f_drm_t = f_drm.to(device, non_blocking=True) if args.use_drums else None
            dec_in = dec_in.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, raw_loss = model(f_mix, f_voc, dec_in, attn_mask, labels=labels, frames_drum=f_drm_t)
                loss = raw_loss / args.grad_acc

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            loss_sum += float(raw_loss.item())
            n_batches += 1

            if b_idx % args.grad_acc == 0 or b_idx == len(train_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                opt_steps += 1

                if opt_steps % 50 == 0:
                    print(
                        f"  [Ep {epoch:02d}] step {opt_steps}/{steps_per_epoch} | "
                        f"loss={loss_sum/n_batches:.4f} | lr={scheduler.get_last_lr()[-2]:.2e} | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                if args.max_steps_per_epoch > 0 and opt_steps >= args.max_steps_per_epoch:
                    break

        train_loss = loss_sum / max(1, n_batches)
        val_m = evaluate_t0_val(
            model, val_ds, device, batch_size=args.batch_size, dtype=amp_dtype, gen_windows=args.gen_val_windows
        )
        # Combined selection: overall F1 + 0.20 * fast-burst recall - 0.05 * val_loss
        sel_score = val_m["gen_f1"] + 0.20 * val_m["burst_rec"] - 0.05 * val_m["val_loss"]
        tag = ""
        if sel_score > best_score:
            best_score = sel_score
            no_improve = 0
            model.save_checkpoint(
                args.out_dir / "best_rhythm_v32",
                tok,
                {"epoch": epoch, "train_loss": train_loss, "sel_score": sel_score, "use_drums": bool(args.use_drums), **val_m},
            )
            tag = " *BEST*"
        else:
            no_improve += 1

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": epoch, "train_loss": train_loss, "sel_score": sel_score, **val_m}) + "\n")
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | T0_val_loss={val_m['val_loss']:.4f} | "
            f"T0_Gen_F1@40ms={val_m['gen_f1']*100:.2f}% (P={val_m['gen_prec']*100:.1f} R={val_m['gen_rec']*100:.1f}) | "
            f"Burst_Rec={val_m['burst_rec']*100:.1f}% | {time.time()-t0:.1f}s{tag}",
            flush=True,
        )
        if args.patience > 0 and no_improve >= args.patience:
            print(f"[Rhythm-v2] Early stop after {args.patience} epochs without improvement.")
            break

    print(f"\n[Done] Best checkpoint -> {args.out_dir / 'best_rhythm_v32'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
