"""Dual-Stem (Full-Mix + BS-Roformer Vocals) Rhythm-Only DIVA-V32 model & codec.

Focuses 100% of OliBomby/Mapperatorinator-v32's 216M capacity on pure charting accuracy (Goal A):
- Zero-initialized Conv1d vocal_adapter fuses GPU-computed 128-mel vocal stem into 128-mel full mix.
- Pure 2-token per-hit rhythm sequence: [TIME_SHIFT(10ms), CIRCLE | HOLD_NOTE] (no X/Y or button-shape noise).
- Controllable density conditioning via V32's native CS token (0..20 => 0.0..10.0 nps, 21 => auto).
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers.modeling_outputs import BaseModelOutput

SCRIPT_DIR = Path(__file__).resolve().parent
for _cand in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "Mapperatorinator" / "osuT5"):
    if _cand.is_dir() and str(_cand) not in sys.path:
        sys.path.insert(0, str(_cand))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from osuT5.event import ContextType, Event, EventType
from osuT5.model import Mapperatorinator
from osuT5.tokenizer import Tokenizer
from diva_tokenizer import (
    DIFF_TO_V32,
    TIER_TO_MAPPER_ID,
    V32_MAX_T_STEP,
    V32_SR,
    V32_WIN_MS,
    V32_WIN_SAMPLES,
)

LABEL_IGNORE_ID = -100
DENSITY_AUTO_BIN = 21
HOLD_BTN_IDS = {4, 5, 6, 7}


@dataclass
class RhythmHit:
    hit_ms: int
    is_hold: bool


def collapse_notes_to_rhythm(notes: np.ndarray, chord_window_ms: int = 15) -> np.ndarray:
    """Collapse simultaneous DIVA notes [[hit_ms, btn_id, px, py], ...] -> [[hit_ms, is_hold], ...]."""
    if len(notes) == 0:
        return np.zeros((0, 2), dtype=np.int32)
    order = np.argsort(notes[:, 0], kind="stable")
    arr = notes[order]
    out: list[tuple[int, int]] = []
    i = 0
    n = len(arr)
    while i < n:
        t0 = int(arr[i, 0])
        is_hold = 1 if int(arr[i, 1]) in HOLD_BTN_IDS else 0
        j = i + 1
        while j < n and (int(arr[j, 0]) - t0) <= chord_window_ms:
            if int(arr[j, 1]) in HOLD_BTN_IDS:
                is_hold = 1
            j += 1
        out.append((t0, is_hold))
        i = j
    return np.asarray(out, dtype=np.int32)


class RhythmV32Codec:
    """2-token per-hit codec reusing V32's pretrained vocabulary (zero vocab resizing)."""

    def __init__(self, tok: Tokenizer) -> None:
        self.tok = tok
        self.sos_id = tok.sos_id
        self.eos_id = tok.eos_id
        self.pad_id = tok.pad_id
        self.map_sos = tok.context_sos[ContextType.MAP]
        self.map_eos = tok.context_eos[ContextType.MAP]

        self.t_start = tok.encode(Event(EventType.TIME_SHIFT, 0))
        self.t_end = tok.encode(Event(EventType.TIME_SHIFT, V32_MAX_T_STEP))
        self.tap_id = tok.encode(Event(EventType.CIRCLE, 0))
        self.hold_id = tok.encode(Event(EventType.HOLD_NOTE, 0))

    @staticmethod
    def nps_to_bin(nps: float | None) -> int:
        if nps is None or nps < 0:
            return DENSITY_AUTO_BIN
        return max(0, min(20, int(round(nps * 2.0))))

    def encode_prefix(
        self,
        *,
        diff: str,
        tier: str,
        density_bin: int,
        song_dur_s: float,
        win_start_s: float,
    ) -> list[int]:
        dur_tok = max(0, min(60, int(round(song_dur_s / 10.0))))
        pos_pct = max(0, min(100, int(round(100.0 * win_start_s / max(song_dur_s, 1.0)))))
        return [
            self.tok.encode(Event(EventType.GAMEMODE, 3)),
            self.tok.encode(Event(EventType.DIFFICULTY, DIFF_TO_V32.get(diff, 9))),
            self.tok.encode(Event(EventType.CS, max(0, min(DENSITY_AUTO_BIN, int(density_bin))))),
            self.tok.encode(Event(EventType.MAPPER, TIER_TO_MAPPER_ID.get(tier, 7600))),
            self.tok.encode(Event(EventType.SONG_LENGTH, dur_tok)),
            self.tok.encode(Event(EventType.SONG_POSITION, pos_pct)),
            self.map_sos,
        ]

    def encode_hits(self, hits: list[tuple[int, int]], win_start_ms: float) -> list[int]:
        ids: list[int] = []
        for hit_ms, is_hold in hits:
            t_step = int(round((hit_ms - win_start_ms) / 10.0))
            if t_step < 0 or t_step > V32_MAX_T_STEP:
                continue
            ids.append(self.t_start + t_step)
            ids.append(self.hold_id if is_hold else self.tap_id)
        return ids

    def decode_tokens(self, token_ids: list[int], win_start_ms: float) -> list[RhythmHit]:
        hits: list[RhythmHit] = []
        cur_t: int | None = None
        for tid in token_ids:
            if tid == self.eos_id or tid == self.map_eos:
                break
            if self.t_start <= tid <= self.t_end:
                cur_t = tid - self.t_start
            elif tid == self.tap_id or tid == self.hold_id:
                if cur_t is not None:
                    hit_ms = max(0, int(round(win_start_ms + cur_t * 10.0)))
                    hits.append(RhythmHit(hit_ms=hit_ms, is_hold=(tid == self.hold_id)))
                    cur_t = None
        hits.sort(key=lambda h: h.hit_ms)
        return hits


class DualStemV32(nn.Module):
    """Wraps pretrained Mapperatorinator-v32 with a zero-init residual vocal-mel fusion adapter."""

    def __init__(self, base: Mapperatorinator, codec: RhythmV32Codec, time_weight: float = 2.0) -> None:
        super().__init__()
        self.base = base
        n_mels = int(base.config.n_mels)  # 128

        # Depthwise-style local transient + channel mixers on vocal & drum log-mel; zero-init last layers
        self.vocal_adapter = nn.Sequential(
            nn.Conv1d(n_mels, n_mels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(n_mels, n_mels, kernel_size=1),
        )
        nn.init.zeros_(self.vocal_adapter[-1].weight)
        nn.init.zeros_(self.vocal_adapter[-1].bias)

        self.drum_adapter = nn.Sequential(
            nn.Conv1d(n_mels, n_mels, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(n_mels, n_mels, kernel_size=1),
        )
        nn.init.zeros_(self.drum_adapter[-1].weight)
        nn.init.zeros_(self.drum_adapter[-1].bias)

        # Upweight TIME_SHIFT tokens so ~90% of gradient sharpens exact hit timing
        class_w = torch.ones(base.config.vocab_size, dtype=torch.float32)
        class_w[codec.t_start : codec.t_end + 1] = float(time_weight)
        self.loss_fn = nn.CrossEntropyLoss(
            weight=class_w,
            ignore_index=LABEL_IGNORE_ID,
            label_smoothing=0.05,
        )

    def _fused_input_features(
        self,
        frames_mix: torch.Tensor,
        frames_vocal: torch.Tensor | None,
        frames_drum: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute (B, n_mels, L) fused features on GPU (Mix + Vocal + optional Drum)."""
        mel = self.base.spectrogram(frames_mix.float())  # (B, L, 128)
        if frames_vocal is not None:
            mel_voc = self.base.spectrogram(frames_vocal.float())
            mel = mel + self.vocal_adapter(mel_voc.transpose(1, 2)).transpose(1, 2)
        if frames_drum is not None:
            mel_drm = self.base.spectrogram(frames_drum.float())
            mel = mel + self.drum_adapter(mel_drm.transpose(1, 2)).transpose(1, 2)
        return mel.transpose(1, 2)  # (B, 128, L)

    def encode_dual(
        self,
        frames_mix: torch.Tensor,
        frames_vocal: torch.Tensor | None,
        frames_drum: torch.Tensor | None = None,
    ) -> BaseModelOutput:
        input_features = self._fused_input_features(frames_mix, frames_vocal, frames_drum)
        return self.base.transformer.get_encoder()(input_features=input_features, return_dict=True)

    def forward(
        self,
        frames_mix: torch.Tensor,
        frames_vocal: torch.Tensor | None,
        decoder_input_ids: torch.Tensor,
        decoder_attention_mask: torch.Tensor,
        labels: torch.Tensor | None = None,
        frames_drum: torch.Tensor | None = None,
    ):
        input_features = self._fused_input_features(frames_mix, frames_vocal, frames_drum)
        dec_embeds = self.base.decoder_embedder(decoder_input_ids)
        out = self.base.transformer(
            input_features=input_features,
            decoder_inputs_embeds=dec_embeds,
            decoder_attention_mask=decoder_attention_mask,
        )
        loss = None
        if labels is not None:
            loss = self.loss_fn(out.logits.float().transpose(1, 2), labels)
        return out, loss

    def save_checkpoint(self, save_dir: Path, tok: Tokenizer, meta: dict[str, Any]) -> None:
        save_dir.mkdir(parents=True, exist_ok=True)
        self.base.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        torch.save(self.vocal_adapter.state_dict(), save_dir / "vocal_adapter.pt")
        drum_pt = save_dir / "drum_adapter.pt"
        if meta.get("use_drums", False):
            torch.save(self.drum_adapter.state_dict(), drum_pt)
        elif drum_pt.is_file():
            drum_pt.unlink()
        (save_dir / "rhythm_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load_checkpoint(cls, ckpt_dir: Path, device: torch.device, local_files_only: bool = True):
        ckpt_path = Path(ckpt_dir)
        has_weights = ckpt_path.is_dir() and (
            (ckpt_path / "model.safetensors").is_file() or (ckpt_path / "pytorch_model.bin").is_file()
        )
        if not has_weights:
            zip_hint = (
                "DIVA_AI_weights_t0ft_optional.zip"
                if "t0ft" in str(ckpt_path).lower()
                else "DIVA_AI_weights_core.zip"
            )
            raise FileNotFoundError(
                f"未找到一阶段采音模型权重：{ckpt_path}\n"
                f"请前往 GitHub Releases 下载 {zip_hint} 并放入项目根目录（重启后会自动解压）。"
            )
        tok = Tokenizer.from_pretrained(str(ckpt_path), local_files_only=local_files_only)
        codec = RhythmV32Codec(tok)
        base = Mapperatorinator.from_pretrained(str(ckpt_path), local_files_only=local_files_only)
        model = cls(base, codec)
        for fname, mod in (("vocal_adapter.pt", model.vocal_adapter), ("drum_adapter.pt", model.drum_adapter)):
            ap = ckpt_path / fname
            if ap.is_file():
                try:
                    sd = torch.load(ap, map_location="cpu", weights_only=True)
                except TypeError:
                    sd = torch.load(ap, map_location="cpu")
                mod.load_state_dict(sd)
        model.to(device)
        return model, tok, codec
