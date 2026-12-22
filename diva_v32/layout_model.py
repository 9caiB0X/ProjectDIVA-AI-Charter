"""Stage-2 Official SEGA T0 Layout Transformer (SegaLayoutTransformer).

Takes a 100%-locked Stage-1 rhythm timeline (hit_ms + is_hold_hint + Mix/Vocal audio features)
and autoregressively generates authentic SEGA Project DIVA Future Tone / Mega Mix+ layouts:
  - Button patterns (31 official classes: △○×□ taps, holds, slides, chain-slides, 2/3/4-note chords)
  - 2D screen coordinates on SEGA's native 12,000-unit grid (gx in 0..40, gy in 0..22)
  - Entry angle (24 bins x 15 deg) + flying S-curve frequency (-2, 0, +2)
  - Multi-note chord formation (vertical stack, compact row, wide arcade split, diagonal)

Architecture: 6-layer Bidirectional Encoder + 6-layer Causal Decoder (~22M params, ~10 min training).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from build_t0_layout_cache import (
    ANGLE_BINS,
    FREQ_VALS,
    GRID_STEP,
    GX_BINS,
    GY_BINS,
    NUM_CHORD_GEOMS,
    NUM_PATTERNS,
    PATTERN_LIST,
)

IN_FEAT_DIM = 42  # 18 rhythm/structure + 24 audio features
BOS_PAT = NUM_PATTERNS
BOS_GX = GX_BINS
BOS_GY = GY_BINS
BOS_ANG = ANGLE_BINS
BOS_FRQ = len(FREQ_VALS)
BOS_CGEOM = NUM_CHORD_GEOMS

# Pattern group indices for ergonomic masking / optional scaling
SINGLE_TAP_PATS = (0, 1, 2, 3)
SINGLE_HOLD_PATS = (4, 5, 6, 7)
SLIDE_PATS = (8, 9, 24)
CHAIN_PATS = (10, 11)
CHORD_2_PATS = (12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24)
CHORD_34_PATS = (25, 26, 27, 28, 29, 30)
HOLD_PATS = (4, 5, 6, 7, 18, 19, 20, 21, 22, 23, 30)


def build_event_input_features(
    hit_ms: np.ndarray,
    is_hold_hint: np.ndarray,
    audio_f: np.ndarray,
    *,
    bpm: float,
    dur_s: float,
    diff: str,
    offset_ms: float = 0.0,
) -> np.ndarray:
    """Build (N, 42) float32 rhythm + audio feature matrix for N beat events."""
    n = len(hit_ms)
    if n == 0:
        return np.zeros((0, IN_FEAT_DIM), dtype=np.float32)

    t = hit_ms.astype(np.float64)
    beat_ms = 60000.0 / max(40.0, float(bpm))
    dt_prev = np.empty(n, dtype=np.float64)
    dt_next = np.empty(n, dtype=np.float64)
    dt_prev[0] = 2000.0
    dt_prev[1:] = np.maximum(1.0, t[1:] - t[:-1])
    dt_next[-1] = 2000.0
    dt_next[:-1] = np.maximum(1.0, t[1:] - t[:-1])

    dt_prev2 = np.full(n, 4000.0, dtype=np.float64)
    dt_next2 = np.full(n, 4000.0, dtype=np.float64)
    if n > 2:
        dt_prev2[2:] = np.maximum(1.0, t[2:] - t[:-2])
        dt_next2[:-2] = np.maximum(1.0, t[2:] - t[:-2])

    # Local note density in +/-500ms (1s) and +/-1000ms (2s) windows
    l1 = np.searchsorted(t, t - 500.0, side="left")
    r1 = np.searchsorted(t, t + 500.0, side="right")
    dens1 = (r1 - l1).astype(np.float64) / 10.0

    l2 = np.searchsorted(t, t - 1000.0, side="left")
    r2 = np.searchsorted(t, t + 1000.0, side="right")
    dens2 = (r2 - l2).astype(np.float64) / 16.0

    # Beat phase & 4-beat bar phase
    rel_beats = (t - float(offset_ms)) / beat_ms
    beat_ang = 2.0 * np.pi * (rel_beats % 1.0)
    bar_ang = 2.0 * np.pi * ((rel_beats / 4.0) % 1.0)

    is_exex = 1.0 if diff == "ex_extreme" else 0.0
    rhythm_f = np.stack([
        np.log1p(dt_prev / 150.0) / 3.0,
        np.log1p(dt_next / 150.0) / 3.0,
        np.clip(dt_prev / beat_ms, 0.0, 8.0) / 4.0,
        np.clip(dt_next / beat_ms, 0.0, 8.0) / 4.0,
        np.log1p(dt_prev2 / 300.0) / 3.0,
        np.log1p(dt_next2 / 300.0) / 3.0,
        (dt_prev <= 0.32 * beat_ms).astype(np.float64),
        (dt_next <= 0.32 * beat_ms).astype(np.float64),
        (dt_prev >= 1.75 * beat_ms).astype(np.float64),
        (dt_next >= 1.75 * beat_ms).astype(np.float64),
        np.clip(dens1, 0.0, 2.0),
        np.clip(dens2, 0.0, 2.0),
        np.clip(t / max(1000.0, dur_s * 1000.0), 0.0, 1.0),
        np.full(n, min(2.0, bpm / 180.0), dtype=np.float64),
        np.full(n, is_exex, dtype=np.float64),
        is_hold_hint.astype(np.float64),
        np.sin(beat_ang),
        np.cos(beat_ang),
    ], axis=1).astype(np.float32)  # (N, 18)

    # Slight extra safety: clip audio features to sane bounds
    af = np.nan_to_num(audio_f.astype(np.float32), nan=0.0, posinf=3.0, neginf=0.0)
    return np.concatenate([rhythm_f, af], axis=1)  # (N, 42)


class SinusoidalPosEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class SegaLayoutTransformer(nn.Module):
    """Bidirectional Rhythm+Audio Encoder -> Autoregressive SEGA Layout Decoder."""

    def __init__(
        self,
        in_dim: int = IN_FEAT_DIM,
        d_model: int = 384,
        nhead: int = 6,
        enc_layers: int = 6,
        dec_layers: int = 6,
        dim_ff: int = 1536,
        dropout: float = 0.12,
        max_len: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.pos_enc = SinusoidalPosEncoding(d_model, max_len=max_len + 16)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)

        # Previous-step layout token embeddings (+1 for BOS)
        self.emb_pat = nn.Embedding(NUM_PATTERNS + 1, d_model)
        self.emb_gx = nn.Embedding(GX_BINS + 1, d_model)
        self.emb_gy = nn.Embedding(GY_BINS + 1, d_model)
        self.emb_ang = nn.Embedding(ANGLE_BINS + 1, d_model)
        self.emb_frq = nn.Embedding(len(FREQ_VALS) + 1, d_model)
        self.emb_cgeom = nn.Embedding(NUM_CHORD_GEOMS + 1, d_model)

        # Fuse previous layout + current aligned encoder hidden state so step i is 100% locked to event i!
        self.dec_in_fuse = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=dec_layers)
        self.dec_norm = nn.LayerNorm(d_model)

        # Intra-step autoregressive heads: h -> pat -> gx -> gy -> (ang, frq, cgeom)
        self.head_pat = nn.Linear(d_model, NUM_PATTERNS)
        self.fuse_gx = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU())
        self.head_gx = nn.Linear(d_model, GX_BINS)
        self.fuse_gy = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU())
        self.head_gy = nn.Linear(d_model, GY_BINS)
        self.fuse_geo = nn.Sequential(nn.Linear(d_model * 2, d_model), nn.GELU())
        self.head_ang = nn.Linear(d_model, ANGLE_BINS)
        self.head_frq = nn.Linear(d_model, len(FREQ_VALS))
        self.head_cgeom = nn.Linear(d_model, NUM_CHORD_GEOMS)

    def encode(self, x_feat: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.pos_enc(self.in_proj(x_feat))
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        return self.enc_norm(h)

    def _prev_embed(
        self,
        prev_pat: torch.Tensor,
        prev_gx: torch.Tensor,
        prev_gy: torch.Tensor,
        prev_ang: torch.Tensor,
        prev_frq: torch.Tensor,
        prev_cgeom: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.emb_pat(prev_pat)
            + self.emb_gx(prev_gx)
            + self.emb_gy(prev_gy)
            + 0.5 * self.emb_ang(prev_ang)
            + 0.25 * self.emb_frq(prev_frq)
            + 0.25 * self.emb_cgeom(prev_cgeom)
        )

    def forward(
        self,
        x_feat: torch.Tensor,
        pat: torch.Tensor,
        gx: torch.Tensor,
        gy: torch.Tensor,
        ang: torch.Tensor,
        frq: torch.Tensor,
        cgeom: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        B, T, _ = x_feat.shape
        device = x_feat.device
        mem = self.encode(x_feat, pad_mask=pad_mask)

        # Shift right with BOS for causal decoding
        def shift_right(t_in: torch.Tensor, bos_val: int) -> torch.Tensor:
            bos = torch.full((B, 1), bos_val, dtype=torch.long, device=device)
            return torch.cat([bos, t_in[:, :-1]], dim=1)

        prev_emb = self._prev_embed(
            shift_right(pat, BOS_PAT),
            shift_right(gx, BOS_GX),
            shift_right(gy, BOS_GY),
            shift_right(ang, BOS_ANG),
            shift_right(frq, BOS_FRQ),
            shift_right(cgeom, BOS_CGEOM),
        )
        dec_in = self.pos_enc(self.dec_in_fuse(torch.cat([prev_emb, mem], dim=-1)))
        causal = torch.triu(torch.ones(T, T, device=device, dtype=torch.bool), diagonal=1)
        h = self.dec_norm(
            self.decoder(
                dec_in, mem,
                tgt_mask=causal,
                tgt_key_padding_mask=pad_mask,
                memory_key_padding_mask=pad_mask,
            )
        )

        # Coupled intra-step heads (teacher-forced)
        logits_pat = self.head_pat(h)
        h_gx = self.fuse_gx(torch.cat([h, self.emb_pat(pat)], dim=-1))
        logits_gx = self.head_gx(h_gx)
        h_gy = self.fuse_gy(torch.cat([h_gx, self.emb_gx(gx)], dim=-1))
        logits_gy = self.head_gy(h_gy)
        h_geo = self.fuse_geo(torch.cat([h_gy, self.emb_gy(gy)], dim=-1))
        logits_ang = self.head_ang(h_geo)
        logits_frq = self.head_frq(h_geo)
        logits_cgeom = self.head_cgeom(h_geo)

        return {
            "pat": logits_pat,
            "gx": logits_gx,
            "gy": logits_gy,
            "ang": logits_ang,
            "frq": logits_frq,
            "cgeom": logits_cgeom,
        }

    @torch.no_grad()
    def generate_window(
        self,
        x_feat: torch.Tensor,
        hit_ms: np.ndarray,
        *,
        bpm: float,
        diff: str,
        lookback_preds: dict[str, list[int]] | None = None,
        temperature: float = 0.72,
        pos_temperature: float = 0.55,
        top_p: float = 0.90,
        chord_bias: float = 0.0,
        slide_bias: float = 0.0,
        allow_chains: bool = True,
    ) -> dict[str, list[int]]:
        """Autoregressively decode a window of up to max_len events (optional lookback prefix)."""
        self.eval()
        device = x_feat.device
        T = x_feat.size(1)
        mem = self.encode(x_feat)  # (1, T, D)

        lb_len = len(lookback_preds["pat"]) if lookback_preds else 0
        out_pat = list(lookback_preds["pat"]) if lookback_preds else []
        out_gx = list(lookback_preds["gx"]) if lookback_preds else []
        out_gy = list(lookback_preds["gy"]) if lookback_preds else []
        out_ang = list(lookback_preds["ang"]) if lookback_preds else []
        out_frq = list(lookback_preds["frq"]) if lookback_preds else []
        out_cgeom = list(lookback_preds["cgeom"]) if lookback_preds else []

        beat_ms = 60000.0 / max(40.0, float(bpm))

        def sample_top_p(logits_1d: torch.Tensor, temp: float) -> int:
            if temp <= 0.05:
                return int(torch.argmax(logits_1d).item())
            scaled = logits_1d / temp
            probs = F.softmax(scaled, dim=-1)
            sorted_p, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_p, dim=-1)
            keep = cum <= top_p
            keep[0] = True
            filtered_p = sorted_p * keep.float()
            filtered_p = filtered_p / filtered_p.sum().clamp_min(1e-8)
            choice = int(torch.multinomial(filtered_p, 1).item())
            return int(sorted_idx[choice].item())

        # Step through positions lb_len .. T-1
        prev_p = torch.full((1, T), BOS_PAT, dtype=torch.long, device=device)
        prev_x = torch.full((1, T), BOS_GX, dtype=torch.long, device=device)
        prev_y = torch.full((1, T), BOS_GY, dtype=torch.long, device=device)
        prev_a = torch.full((1, T), BOS_ANG, dtype=torch.long, device=device)
        prev_f = torch.full((1, T), BOS_FRQ, dtype=torch.long, device=device)
        prev_c = torch.full((1, T), BOS_CGEOM, dtype=torch.long, device=device)

        for k in range(lb_len):
            if k + 1 < T:
                prev_p[0, k + 1] = out_pat[k]
                prev_x[0, k + 1] = out_gx[k]
                prev_y[0, k + 1] = out_gy[k]
                prev_a[0, k + 1] = out_ang[k]
                prev_f[0, k + 1] = out_frq[k]
                prev_c[0, k + 1] = out_cgeom[k]

        # Track consecutive slides & cooldown to prevent autoregressive <- -> <- -> ping-pong loops!
        consec_slides = 0
        non_slide_since = 99
        for k in range(lb_len):
            if out_pat[k] in SLIDE_PATS or out_pat[k] in CHAIN_PATS:
                consec_slides += 1
                non_slide_since = 0
            else:
                consec_slides = 0
                non_slide_since += 1

        for t_idx in range(lb_len, T):
            L = t_idx + 1
            pe = self._prev_embed(
                prev_p[:, :L], prev_x[:, :L], prev_y[:, :L],
                prev_a[:, :L], prev_f[:, :L], prev_c[:, :L],
            )
            dec_in = self.pos_enc(self.dec_in_fuse(torch.cat([pe, mem[:, :L]], dim=-1)))
            causal = torch.triu(torch.ones(L, L, device=device, dtype=torch.bool), diagonal=1)
            h_all = self.dec_norm(self.decoder(dec_in, mem, tgt_mask=causal))
            h = h_all[:, -1, :]  # (1, D)

            # 1) Pattern logits + authentic SEGA ergonomic & musical guardrails
            lp = self.head_pat(h)[0].clone()
            if chord_bias != 0.0:
                for p in CHORD_2_PATS:
                    lp[p] += chord_bias
                for p in CHORD_34_PATS:
                    lp[p] += chord_bias * 0.65
            if slide_bias != 0.0:
                for p in SLIDE_PATS + CHAIN_PATS:
                    lp[p] += slide_bias
            if (not allow_chains) or diff != "ex_extreme":
                for p in CHAIN_PATS:
                    lp[p] = -1e9

            dt_prev = float(hit_ms[t_idx] - hit_ms[t_idx - 1]) if t_idx > 0 else 2000.0
            dt_next = float(hit_ms[t_idx + 1] - hit_ms[t_idx]) if t_idx + 1 < T else 2000.0
            in_fast_stream = (dt_prev <= 0.32 * beat_ms) and (dt_next <= 0.32 * beat_ms)

            # Real SEGA slide rules:
            # - Single slides punctuate sustained beats / phrase ends (dt_next >= 0.72 beat), NEVER rapid 1/8 or 1/16 streams
            # - Chain slides require clear open sustain (dt_next >= 1.15 beat)
            # - Kill autoregressive <- -> <- -> ping-pong loops (max 2 consecutive slides, then >= 3 non-slide beats cooldown)
            if slide_bias <= -50.0:
                for p in SLIDE_PATS + CHAIN_PATS:
                    lp[p] = -1e9
            else:
                if dt_next < 0.72 * beat_ms or dt_prev < 0.45 * beat_ms:
                    for p in SLIDE_PATS + CHAIN_PATS:
                        lp[p] = -1e9
                else:
                    if dt_next < 1.15 * beat_ms:
                        for p in CHAIN_PATS:
                            lp[p] = -1e9
                    if consec_slides >= 2 or (consec_slides == 0 and non_slide_since < 3):
                        for p in SLIDE_PATS + CHAIN_PATS:
                            lp[p] = -1e9
                    elif consec_slides == 1:
                        for p in SLIDE_PATS:
                            lp[p] -= 1.2
                        for p in CHAIN_PATS:
                            lp[p] = -1e9

            if in_fast_stream:
                # Inside ultra-fast 1/16 streams: keep crisp single taps (SEGA ergonomics!)
                for p in HOLD_PATS + SLIDE_PATS + CHAIN_PATS + CHORD_34_PATS:
                    lp[p] = -1e9
                for p in CHORD_2_PATS:
                    lp[p] -= 4.5
            elif dt_next < 190.0:
                # Never place a Hold or Chain-Slide immediately before another tight hit
                for p in HOLD_PATS + CHAIN_PATS:
                    lp[p] = -1e9

            pat_i = sample_top_p(lp, temperature)
            if pat_i in SLIDE_PATS or pat_i in CHAIN_PATS:
                consec_slides += 1
                non_slide_since = 0
            else:
                consec_slides = 0
                non_slide_since += 1
            pat_t = torch.tensor([pat_i], dtype=torch.long, device=device)

            # 2) Anchor gx (clamp to safe visual screen margins [4..36] -> 48k..432k + anti-edge ping-pong)
            h_gx = self.fuse_gx(torch.cat([h, self.emb_pat(pat_t)], dim=-1))
            lgx = self.head_gx(h_gx)[0].clone()
            lgx[:4] = -1e9
            lgx[37:] = -1e9
            if len(out_gx) >= 2:
                g1, g2 = out_gx[-1], out_gx[-2]
                if (g1 <= 7 or g1 >= 33) and abs(g1 - g2) <= 3:
                    lgx[g2] -= 3.5
                    if len(out_gx) >= 3 and out_gx[-3] == g1:
                        lgx[g2] -= 4.0
                        lgx[g1] -= 2.0
            gx_i = sample_top_p(lgx, pos_temperature)
            gx_t = torch.tensor([gx_i], dtype=torch.long, device=device)

            # 3) Anchor gy (clamp to safe visual screen margins [4..18] -> 48k..216k)
            h_gy = self.fuse_gy(torch.cat([h_gx, self.emb_gx(gx_t)], dim=-1))
            lgy = self.head_gy(h_gy)[0].clone()
            lgy[:4] = -1e9
            lgy[19:] = -1e9
            gy_i = sample_top_p(lgy, pos_temperature)
            gy_t = torch.tensor([gy_i], dtype=torch.long, device=device)

            # 4) Angle, freq, chord geometry
            h_geo = self.fuse_geo(torch.cat([h_gy, self.emb_gy(gy_t)], dim=-1))
            ang_i = sample_top_p(self.head_ang(h_geo)[0], pos_temperature)
            frq_i = sample_top_p(self.head_frq(h_geo)[0], pos_temperature)
            cgeom_i = sample_top_p(self.head_cgeom(h_geo)[0], pos_temperature)

            out_pat.append(pat_i)
            out_gx.append(gx_i)
            out_gy.append(gy_i)
            out_ang.append(ang_i)
            out_frq.append(frq_i)
            out_cgeom.append(cgeom_i)

            if t_idx + 1 < T:
                prev_p[0, t_idx + 1] = pat_i
                prev_x[0, t_idx + 1] = gx_i
                prev_y[0, t_idx + 1] = gy_i
                prev_a[0, t_idx + 1] = ang_i
                prev_f[0, t_idx + 1] = frq_i
                prev_c[0, t_idx + 1] = cgeom_i

        return {
            "pat": out_pat,
            "gx": out_gx,
            "gy": out_gy,
            "ang": out_ang,
            "frq": out_frq,
            "cgeom": out_cgeom,
        }


def expand_event_to_dsc_targets(
    hit_ms: int,
    pat_id: int,
    gx: int,
    gy: int,
    ang_bin: int,
    frq_cls: int,
    cgeom: int,
    *,
    gap_next_ms: int,
    beat_ms: float,
) -> list[tuple[int, int, int, int, int, int, int, int]]:
    """Expand one predicted layout event into Future Tone DSC targets:
    Returns list of (hit_ms, dsc_type, pos_x, pos_y, angle, distance, amplitude, frequency).
    """
    btns = PATTERN_LIST[pat_id]
    ax = max(48_000, min(432_000, gx * GRID_STEP))
    ay = max(48_000, min(216_000, gy * GRID_STEP))
    angle = (ang_bin * 15_000) - 180_000
    freq = FREQ_VALS[frq_cls]
    dist = 300_000
    amp = 500

    # Map compact btn_id -> FT DSC target_type
    def to_dsc_type(b: int) -> int:
        if b < 8:
            return b
        if b == 8:
            return 12  # Slide L
        if b == 9:
            return 13  # Slide R
        if b == 10:
            return 15  # Chain Slide L start
        return 16      # Chain Slide R start

    # Special handling: Authentic SEGA Future Tone Chain Slide (ALL pieces use type=15/16!)
    # Verified directly from SEGA pv_001/pv_002: step_dt = beat_ms/8 (~43ms), first dx = +/-17000, rest dx = +/-9000!
    if len(btns) == 1 and btns[0] in (10, 11):
        is_left = (btns[0] == 10)
        direction = -1 if is_left else 1
        if gap_next_ms >= int(round(beat_ms * 1.10)):
            rail_step_ms = max(35.0, min(55.0, beat_ms / 8.0))
            usable_ms = min(beat_ms * 1.75, gap_next_ms - max(150.0, beat_ms * 0.45))
            n_pieces = max(4, min(14, int(usable_ms // rail_step_ms) + 1))
            # Exact SEGA spacing: 0, 17000, 26000, 35000, ... (+17k first, +9k each next)
            span_x = 17_000 + 9_000 * max(0, n_pieces - 2)
            end_x = ax + direction * span_x
            if end_x < 48_000:
                ax = min(432_000, 48_000 - direction * span_x)
            elif end_x > 432_000:
                ax = max(48_000, 432_000 - direction * span_x)
            out = []
            chain_type = 15 if is_left else 16
            for k in range(n_pieces):
                dx = 0 if k == 0 else direction * (17_000 + 9_000 * (k - 1))
                px = max(36_000, min(444_000, ax + dx))
                t_piece = int(round(hit_ms + k * rail_step_ms))
                out.append((t_piece, chain_type, px, ay, angle, dist, amp, freq))
            return out
        # Tight gap -> clean single slide
        return [(hit_ms, 12 if is_left else 13, ax, ay, angle, dist, amp, freq)]

    # Single note
    if len(btns) == 1:
        return [(hit_ms, to_dsc_type(btns[0]), ax, ay, angle, dist, amp, freq)]

    # Multi-note chord (size 2, 3, or 4) using official SEGA formations!
    k = len(btns)
    offsets: list[tuple[int, int]] = []
    if k == 4:
        # Classic SEGA 4-note quad: neat horizontal row (dx=40k) centered around ax
        if cgeom in (0, 1):
            # 2x2 neat box
            offsets = [(-24_000, -18_000), (24_000, -18_000), (-24_000, 18_000), (24_000, 18_000)]
        else:
            offsets = [(-54_000, 0), (-18_000, 0), (18_000, 0), (54_000, 0)]
    elif k == 3:
        if cgeom in (0, 1):
            offsets = [(0, -24_000), (0, 0), (0, 24_000)]
        else:
            offsets = [(-36_000, 0), (0, 0), (36_000, 0)]
    else:  # k == 2
        if btns == (8, 9):
            # Double slide L+R: symmetric horizontal split (left goes left, right goes right)
            offsets = [(-48_000, 0), (48_000, 0)]
        elif cgeom == 0:
            offsets = [(0, -14_000), (0, 14_000)]       # vertical down
        elif cgeom == 1:
            offsets = [(0, 14_000), (0, -14_000)]       # vertical up
        elif cgeom == 2:
            offsets = [(-20_000, 0), (20_000, 0)]       # compact horizontal
        elif cgeom == 3:
            offsets = [(-60_000, 0), (60_000, 0)]       # wide arcade split
        else:
            offsets = [(-16_000, -14_000), (16_000, 14_000)]  # diagonal

    out = []
    for b, (dx, dy) in zip(btns, offsets):
        px = max(48_000, min(432_000, ax + dx))
        py = max(48_000, min(222_000, ay + dy))
        out.append((hit_ms, to_dsc_type(b), px, py, angle, dist, amp, freq))
    return out
