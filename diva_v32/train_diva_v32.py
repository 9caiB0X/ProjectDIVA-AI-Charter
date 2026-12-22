"""Fine-tune OliBomby/Mapperatorinator-v32 directly on Project DIVA (T0/T1/T2).

Key features:
- Zero vocabulary surgery: reuses V32's pretrained 240M varwhisper-small Audio Encoder + Autoregressive Decoder.
- Generates exact 10ms timing + 12 DIVA button types (Tri/Cir/Cro/Squ Tap/Hold, Slide/Chain L/R) + 2D screen (X, Y).
- 20% lookback conditioning during training for seamless full-song sliding-window generation.
- Tier conditioning via V32's native MAPPER prefix token (T0=7600, T1=7601, T2=7602) + WeightedRandomSampler.
- Deterministic song_key hash train/val split (zero cross-stage leakage) + T0-only checkpoint selection.

Usage on AutoDL (RTX 4090 24GB):
    python diva_v32/train_diva_v32.py --data-dir /root/autodl-tmp/diva_v32_pack \
        --out-dir /root/autodl-tmp/out/stage1 --epochs 12 --batch-size 8 --grad-acc 4 \
        --lr 1e-4 --tier-probs 0.5,0.25,0.25 --grad-ckpt --num-workers 4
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

# Allow importing osuT5 both locally (Mapperatorinator/osuT5) and inside unpacked AutoDL pack
SCRIPT_DIR = Path(__file__).resolve().parent
for cand in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "Mapperatorinator" / "osuT5"):
    if cand.is_dir() and str(cand) not in sys.path:
        sys.path.insert(0, str(cand))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from osuT5.model import Mapperatorinator
from osuT5.tokenizer import Tokenizer
from diva_tokenizer import (
    DivaV32Codec,
    V32_SR,
    V32_WIN_MS,
    V32_WIN_SAMPLES,
)

LABEL_IGNORE_ID = -100
TIER_TO_IDX = {"T0": 0, "T1": 1, "T2": 2}


def load_audio_16k(path: Path) -> np.ndarray:
    """Load 16 kHz mono float32 waveform, peak-normalized."""
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim == 2:
        y = y.mean(axis=1)
    if sr != V32_SR:
        import librosa
        y = librosa.resample(y, orig_sr=sr, target_sr=V32_SR)
    peak = float(np.max(np.abs(y))) if len(y) else 0.0
    if peak > 1e-6:
        y = y / peak
    return y.astype(np.float32, copy=False)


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


class DivaV32Dataset(Dataset):
    def __init__(
        self,
        data_dir: Path,
        songs: list[dict[str, Any]],
        codec: DivaV32Codec,
        *,
        samples_per_chart: int = 10,
        max_tgt_len: int = 768,
        lookback_frac: float = 0.20,
        lookback_prob: float = 0.50,
        augment: bool = True,
        preload_ram: bool = False,
    ) -> None:
        self.data_dir = data_dir
        self.codec = codec
        self.samples_per_chart = samples_per_chart if augment else 1
        self.max_tgt_len = max_tgt_len
        self.lookback_frac = lookback_frac
        self.lookback_prob = lookback_prob
        self.augment = augment

        self.audio_paths: dict[str, Path] = {}
        self.audio_cache: dict[str, np.ndarray] = {}
        self.items: list[tuple[str, str, str, float, np.ndarray]] = []
        # (song_key, tier, diff, duration_s, notes_int32[N, 4])

        for s in songs:
            sk = s["song_key"]
            ap = data_dir / s["audio_file"]
            self.audio_paths[sk] = ap
            if preload_ram:
                y = load_audio_16k(ap)
                # Store as int16 in RAM to halve memory footprint (~10 GB for 1600 songs)
                self.audio_cache[sk] = np.clip(y * 32767.0, -32768, 32767).astype(np.int16)
            tier = str(s.get("tier", "T2"))
            dur_s = float(s["duration_s"])
            for ch in s["charts"]:
                notes = np.asarray(ch["notes"], dtype=np.int32)
                if len(notes) < 20:
                    continue
                self.items.append((sk, tier, str(ch["diff"]), dur_s, notes))

    def __len__(self) -> int:
        return len(self.items) * self.samples_per_chart

    def sample_weights(self, tier_probs: tuple[float, float, float]) -> np.ndarray:
        tiers = np.array([TIER_TO_IDX.get(it[1], 2) for it in self.items], dtype=np.int64)
        counts = np.bincount(tiers, minlength=3).astype(np.float64)
        probs = np.where(counts > 0, np.array(tier_probs, dtype=np.float64), 0.0)
        probs = probs / max(probs.sum(), 1e-12)
        per_item = probs[tiers] / np.maximum(counts[tiers], 1.0)
        return np.tile(per_item, self.samples_per_chart)

    def _get_audio(self, sk: str) -> np.ndarray:
        if sk in self.audio_cache:
            return self.audio_cache[sk].astype(np.float32) * (1.0 / 32767.0)
        return load_audio_16k(self.audio_paths[sk])

    def _slice_window(
        self,
        sk: str,
        tier: str,
        diff: str,
        dur_s: float,
        notes: np.ndarray,
        win_start_s: float,
        use_lookback: bool,
    ) -> tuple[np.ndarray, list[int], list[int]]:
        y = self._get_audio(sk)
        st_samp = int(round(win_start_s * V32_SR))
        ed_samp = st_samp + V32_WIN_SAMPLES
        frames = np.zeros(V32_WIN_SAMPLES, dtype=np.float32)
        if st_samp < len(y):
            avail = min(len(y), ed_samp) - st_samp
            frames[:avail] = y[st_samp : st_samp + avail]
        if self.augment:
            frames *= random.uniform(0.85, 1.15)

        win_start_ms = win_start_s * 1000.0
        win_end_ms = win_start_ms + V32_WIN_MS - 5.0
        lo = int(np.searchsorted(notes[:, 0], win_start_ms, side="left"))
        hi = int(np.searchsorted(notes[:, 0], win_end_ms, side="right"))
        sub = notes[lo:hi]

        prefix = self.codec.encode_prefix(
            diff=diff, tier=tier, song_dur_s=dur_s, win_start_s=win_start_s
        )
        lb_cutoff_ms = win_start_ms + (V32_WIN_MS * self.lookback_frac if use_lookback else -1.0)
        lb_notes = [tuple(map(int, r)) for r in sub if r[0] < lb_cutoff_ms]
        tgt_notes = [tuple(map(int, r)) for r in sub if r[0] >= lb_cutoff_ms]

        lb_ids = self.codec.encode_notes(lb_notes, win_start_ms)
        tgt_ids = self.codec.encode_notes(tgt_notes, win_start_ms)

        full_seq = prefix + lb_ids + tgt_ids + [self.codec.map_eos, self.codec.eos_id]
        if len(full_seq) > self.max_tgt_len + 1:
            full_seq = full_seq[: self.max_tgt_len] + [self.codec.eos_id]

        dec_in = full_seq[:-1]
        labels = list(full_seq[1:])
        # Mask prefix + lookback tokens from loss (supervise starting from first target token)
        n_masked = max(0, len(prefix) - 1 + len(lb_ids))
        for i in range(min(n_masked, len(labels))):
            labels[i] = LABEL_IGNORE_ID

        return frames, dec_in, labels

    def __getitem__(self, idx: int):
        sk, tier, diff, dur_s, notes = self.items[idx % len(self.items)]
        max_start = max(0.0, dur_s - V32_WIN_MS / 1000.0)
        if self.augment:
            win_start_s = random.uniform(0.0, max_start) if max_start > 0 else 0.0
            use_lb = (win_start_s > 2.0) and (random.random() < self.lookback_prob)
        else:
            win_start_s = max_start * 0.5
            use_lb = False
        return self._slice_window(sk, tier, diff, dur_s, notes, win_start_s, use_lb)


def make_collate(pad_id: int):
    def collate(batch):
        frames = torch.from_numpy(np.stack([b[0] for b in batch], axis=0))
        max_len = max(len(b[1]) for b in batch)
        B = len(batch)
        dec_in = torch.full((B, max_len), pad_id, dtype=torch.long)
        attn_mask = torch.zeros((B, max_len), dtype=torch.long)
        labels = torch.full((B, max_len), LABEL_IGNORE_ID, dtype=torch.long)
        for i, (_, di, lb) in enumerate(batch):
            L = len(di)
            dec_in[i, :L] = torch.tensor(di, dtype=torch.long)
            attn_mask[i, :L] = 1
            labels[i, :L] = torch.tensor(lb, dtype=torch.long)
        return frames, dec_in, attn_mask, labels
    return collate


@torch.no_grad()
def evaluate_t0_val(
    model: Mapperatorinator,
    val_ds: DivaV32Dataset,
    device: torch.device,
    *,
    batch_size: int = 8,
    dtype: torch.dtype = torch.bfloat16,
) -> float:
    """Compute mean token cross-entropy loss over 3 fixed windows per T0 validation chart."""
    model.eval()
    collate = make_collate(val_ds.codec.pad_id)
    samples = []
    for sk, tier, diff, dur_s, notes in val_ds.items:
        max_start = max(0.0, dur_s - V32_WIN_MS / 1000.0)
        for frac in (0.20, 0.50, 0.78):
            st = max_start * frac
            samples.append(val_ds._slice_window(sk, "T0", diff, dur_s, notes, st, use_lookback=(frac > 0.25)))

    total_loss = 0.0
    total_toks = 0
    for i in range(0, len(samples), batch_size):
        frames, dec_in, attn_mask, labels = collate(samples[i : i + batch_size])
        frames = frames.to(device, non_blocking=True)
        dec_in = dec_in.to(device, non_blocking=True)
        attn_mask = attn_mask.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        n_tok = int((labels != LABEL_IGNORE_ID).sum().item())
        if n_tok == 0:
            continue
        with torch.amp.autocast("cuda", dtype=dtype, enabled=(device.type == "cuda")):
            out = model(
                frames=frames,
                decoder_input_ids=dec_in,
                decoder_attention_mask=attn_mask,
                labels=labels,
            )
        total_loss += float(out.loss.item()) * n_tok
        total_toks += n_tok
    return total_loss / max(1, total_toks)


def main() -> int:
    parser = argparse.ArgumentParser(description="Fine-tune Mapperatorinator-v32 on Project DIVA.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory with manifest.json and audio_16k/")
    parser.add_argument("--base-model", type=str, default="OliBomby/Mapperatorinator-v32")
    parser.add_argument("--out-dir", type=Path, default=Path("checkpoints_diva_v32"))
    parser.add_argument("--tiers", nargs="+", default=None, help="Optional filter e.g. T0 for Stage 2 cooldown")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-acc", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--encoder-lr-mult", type=float, default=0.3,
                        help="Lower LR multiplier for pretrained Whisper audio encoder (preserves audio features)")
    parser.add_argument("--freeze-encoder", action="store_true",
                        help="Freeze pretrained Whisper audio encoder (2x faster, lower VRAM on 8GB GPUs)")
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--tier-probs", type=str, default="0.5,0.25,0.25")
    parser.add_argument("--samples-per-chart", type=int, default=10)
    parser.add_argument("--max-tgt-len", type=int, default=768)
    parser.add_argument("--val-ratio", type=float, default=0.10)
    parser.add_argument("--val-split-file", type=Path, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--grad-ckpt", action="store_true", help="Enable gradient checkpointing to save VRAM")
    parser.add_argument("--preload-ram", action="store_true", help="Preload 16kHz int16 audio into RAM (AutoDL 60GB+)")
    parser.add_argument("--max-songs", type=int, default=0, help="Debug limit (0=all)")
    parser.add_argument("--max-steps-per-epoch", type=int, default=0, help="Debug limit (0=all)")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[DIVA-V32] Device={device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}) dtype={amp_dtype}")

    tok = Tokenizer.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    codec = DivaV32Codec(tok)

    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    songs = list(manifest["songs"])
    if args.tiers:
        allow = {t.upper() for t in args.tiers}
        songs = [s for s in songs if str(s.get("tier", "")).upper() in allow]
    if args.max_songs > 0:
        songs = songs[: args.max_songs]

    train_songs, val_songs = split_songs_deterministic(
        songs, val_ratio=args.val_ratio, seed=args.seed, val_split_file=args.val_split_file
    )
    t0_val_songs = [s for s in val_songs if str(s.get("tier", "")).upper() == "T0"] or val_songs
    print(f"[DIVA-V32] Split: {len(train_songs)} train / {len(val_songs)} val (T0 val={len(t0_val_songs)})")

    train_ds = DivaV32Dataset(
        args.data_dir, train_songs, codec,
        samples_per_chart=args.samples_per_chart,
        max_tgt_len=args.max_tgt_len,
        augment=True,
        preload_ram=args.preload_ram,
    )
    val_ds = DivaV32Dataset(
        args.data_dir, t0_val_songs, codec,
        samples_per_chart=1,
        max_tgt_len=args.max_tgt_len,
        augment=False,
        preload_ram=args.preload_ram,
    )

    collate = make_collate(codec.pad_id)
    if args.tier_probs and not args.tiers:
        tp = tuple(float(x) for x in args.tier_probs.split(","))
        weights = train_ds.sample_weights(tp)
        sampler = WeightedRandomSampler(torch.from_numpy(weights), num_samples=len(train_ds), replacement=True)
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, sampler=sampler,
            num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate,
        )
        print(f"[DIVA-V32] Tier-weighted sampling: {tp}")
    else:
        train_loader = DataLoader(
            train_ds, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=True, drop_last=True, collate_fn=collate,
        )

    print(f"[DIVA-V32] Loading pretrained {args.base_model} ...")
    model = Mapperatorinator.from_pretrained(args.base_model, local_files_only=args.local_files_only)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.transformer, "config"):
            model.transformer.config.use_cache = False
    model.to(device)
    if args.freeze_encoder:
        for name, p in model.named_parameters():
            if ".encoder." in name:
                p.requires_grad = False
    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[DIVA-V32] Model ready: {n_train / 1e6:.1f}M trainable / {n_total / 1e6:.1f}M total "
          f"(grad_ckpt={args.grad_ckpt}, freeze_encoder={args.freeze_encoder})")

    # Separate lower LR for pretrained Whisper audio encoder vs decoder/embeddings
    enc_params, dec_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ".encoder." in name:
            enc_params.append(p)
        else:
            dec_params.append(p)
    param_groups = []
    if enc_params:
        param_groups.append({"params": enc_params, "lr": args.lr * args.encoder_lr_mult})
    param_groups.append({"params": dec_params, "lr": args.lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

    steps_per_epoch = math.ceil(len(train_loader) / args.grad_acc)
    if args.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_opt_steps = max(1, steps_per_epoch * args.epochs)
    warmup_steps = int(total_opt_steps * args.warmup_ratio)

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

    best_val_loss = float("inf")
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        n_batches = 0
        opt_steps_this_epoch = 0

        for b_idx, (frames, dec_in, attn_mask, labels) in enumerate(train_loader, start=1):
            frames = frames.to(device, non_blocking=True)
            dec_in = dec_in.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    frames=frames,
                    decoder_input_ids=dec_in,
                    decoder_attention_mask=attn_mask,
                    labels=labels,
                )
                loss = out.loss / args.grad_acc

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            loss_sum += float(out.loss.item())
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
                global_step += 1
                opt_steps_this_epoch += 1

                if opt_steps_this_epoch % 50 == 0:
                    print(
                        f"  [Ep {epoch:02d}] step {opt_steps_this_epoch}/{steps_per_epoch} | "
                        f"loss={loss_sum/n_batches:.4f} | lr={scheduler.get_last_lr()[-1]:.2e} | {time.time()-t0:.0f}s",
                        flush=True,
                    )
                if args.max_steps_per_epoch > 0 and opt_steps_this_epoch >= args.max_steps_per_epoch:
                    break

        train_loss = loss_sum / max(1, n_batches)
        val_loss = evaluate_t0_val(model, val_ds, device, batch_size=args.batch_size, dtype=amp_dtype)
        tag = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_dir = args.out_dir / "best_diva_v32"
            model.save_pretrained(save_dir)
            tok.save_pretrained(save_dir)
            (save_dir / "diva_meta.json").write_text(
                json.dumps(
                    {"epoch": epoch, "train_loss": train_loss, "t0_val_loss": val_loss, "base_model": args.base_model},
                    indent=2,
                ),
                encoding="utf-8",
            )
            tag = " *BEST*"

        with history_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": epoch, "train_loss": train_loss, "t0_val_loss": val_loss}) + "\n")
        print(
            f"Epoch {epoch:02d}/{args.epochs} | train_loss={train_loss:.4f} | T0_val_loss={val_loss:.4f} | "
            f"{time.time()-t0:.1f}s{tag}",
            flush=True,
        )

    print(f"\n[Done] Best T0 val loss={best_val_loss:.4f} -> {args.out_dir / 'best_diva_v32'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
