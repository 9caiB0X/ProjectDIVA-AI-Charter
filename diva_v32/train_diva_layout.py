"""Train Stage-2 Official SEGA T0 Layout Transformer (SegaLayoutTransformer).

Trains purely on 294 SEGA official T0 songs (422 extreme + ex_extreme charts)
using exact val_song_keys.json split (zero leakage).
Typical runtime on RTX 3060 Ti: ~6-8 minutes for 40 epochs (~22M params, bf16).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SCRIPT_DIR = Path(__file__).resolve().parent
for _p in (SCRIPT_DIR, SCRIPT_DIR.parent, SCRIPT_DIR.parent / "Mapperatorinator" / "osuT5"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from build_t0_layout_cache import (
    ANGLE_BINS,
    GRID_STEP,
    GX_BINS,
    GY_BINS,
    PATTERN_LIST,
    PATTERN_MIRROR_ID,
)
from layout_model import (
    CHORD_2_PATS,
    CHORD_34_PATS,
    IN_FEAT_DIM,
    SLIDE_PATS,
    CHAIN_PATS,
    SegaLayoutTransformer,
    build_event_input_features,
)

CHORD_PAT_SET = set(CHORD_2_PATS + CHORD_34_PATS)
SLIDE_PAT_SET = set(SLIDE_PATS + CHAIN_PATS)
MIRROR_LUT = np.array(PATTERN_MIRROR_ID, dtype=np.int64)


class T0LayoutDataset(Dataset):
    def __init__(
        self,
        charts: list[dict[str, Any]],
        *,
        seq_len: int = 128,
        samples_per_chart: int = 12,
        augment: bool = True,
    ) -> None:
        self.charts = charts
        self.seq_len = seq_len
        self.samples_per_chart = samples_per_chart if augment else 1
        self.augment = augment

    def __len__(self) -> int:
        return len(self.charts) * self.samples_per_chart

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        c = self.charts[idx % len(self.charts)]
        n = len(c["hit_ms"])
        L = self.seq_len

        if n <= L:
            st = 0
            ed = n
        elif self.augment:
            # 12% song-start focus so intro layouts are super crisp
            st = 0 if random.random() < 0.12 else random.randint(0, n - L)
            ed = st + L
        else:
            st = max(0, (n - L) // 2)
            ed = st + L

        hit_ms = c["hit_ms"][st:ed].astype(np.int64).copy()
        is_hold = c["is_hold"][st:ed].astype(np.float32).copy()
        audio_f = c["audio_f"][st:ed].astype(np.float32).copy()
        pat = c["pat_id"][st:ed].astype(np.int64).copy()
        gx = c["gx"][st:ed].astype(np.int64).copy()
        gy = c["gy"][st:ed].astype(np.int64).copy()
        ang = c["ang_bin"][st:ed].astype(np.int64).copy()
        frq = c["frq_cls"][st:ed].astype(np.int64).copy()
        cgeom = c["c_geom"][st:ed].astype(np.int64).copy()

        if self.augment:
            # 50% horizontal screen mirror flip (2x layout diversity!)
            if random.random() < 0.50:
                gx = (GX_BINS - 1) - gx
                pat = MIRROR_LUT[pat]
                ang = (-ang) % ANGLE_BINS
                frq = 2 - frq
            # Slight robustness jitter matching Stage-1 +/-8ms timing & hold-hint dropout
            if random.random() < 0.50:
                hit_ms = np.maximum(0, hit_ms + np.random.randint(-8, 9, size=len(hit_ms)))
                hit_ms.sort()
            if random.random() < 0.25:
                is_hold *= 0.0
            # Mild audio gain/noise augmentation
            if random.random() < 0.50:
                audio_f = audio_f * random.uniform(0.90, 1.10) + np.random.normal(0.0, 0.02, audio_f.shape).astype(np.float32)

        off_ms = float(c["hit_ms"][0]) if len(c["hit_ms"]) else 0.0
        x_feat = build_event_input_features(
            hit_ms, is_hold, audio_f,
            bpm=float(c["bpm"]), dur_s=float(c["dur_s"]), diff=str(c["diff"]), offset_ms=off_ms,
        )

        cur_len = len(hit_ms)
        pad_len = L - cur_len
        valid_mask = np.zeros(L, dtype=np.bool_)
        valid_mask[:cur_len] = True

        if pad_len > 0:
            x_feat = np.pad(x_feat, ((0, pad_len), (0, 0)), mode="constant")
            pat = np.pad(pat, (0, pad_len), mode="constant")
            gx = np.pad(gx, (0, pad_len), mode="constant")
            gy = np.pad(gy, (0, pad_len), mode="constant")
            ang = np.pad(ang, (0, pad_len), mode="constant")
            frq = np.pad(frq, (0, pad_len), mode="constant")
            cgeom = np.pad(cgeom, (0, pad_len), mode="constant")

        return {
            "x_feat": torch.from_numpy(x_feat),
            "pat": torch.from_numpy(pat),
            "gx": torch.from_numpy(gx),
            "gy": torch.from_numpy(gy),
            "ang": torch.from_numpy(ang),
            "frq": torch.from_numpy(frq),
            "cgeom": torch.from_numpy(cgeom),
            "valid": torch.from_numpy(valid_mask),
        }


def compute_loss_and_metrics(
    out: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, dict[str, float]]:
    valid = batch["valid"]  # (B, T) bool
    m = valid.reshape(-1)

    pat_gt = batch["pat"].reshape(-1)[m]
    gx_gt = batch["gx"].reshape(-1)[m]
    gy_gt = batch["gy"].reshape(-1)[m]
    ang_gt = batch["ang"].reshape(-1)[m]
    frq_gt = batch["frq"].reshape(-1)[m]
    cg_gt = batch["cgeom"].reshape(-1)[m]

    lp = out["pat"].float().reshape(-1, out["pat"].size(-1))[m]
    lx = out["gx"].float().reshape(-1, out["gx"].size(-1))[m]
    ly = out["gy"].float().reshape(-1, out["gy"].size(-1))[m]
    la = out["ang"].float().reshape(-1, out["ang"].size(-1))[m]
    lf = out["frq"].float().reshape(-1, out["frq"].size(-1))[m]
    lc = out["cgeom"].float().reshape(-1, out["cgeom"].size(-1))[m]

    loss_pat = F.cross_entropy(lp, pat_gt, label_smoothing=0.03)
    loss_gx = F.cross_entropy(lx, gx_gt, label_smoothing=0.05)
    loss_gy = F.cross_entropy(ly, gy_gt, label_smoothing=0.05)
    loss_ang = F.cross_entropy(la, ang_gt, label_smoothing=0.05)
    loss_frq = F.cross_entropy(lf, frq_gt)

    is_chord = torch.zeros_like(pat_gt, dtype=torch.bool)
    for pid in CHORD_PAT_SET:
        is_chord |= (pat_gt == pid)
    if is_chord.any():
        loss_cg = F.cross_entropy(lc[is_chord], cg_gt[is_chord])
    else:
        loss_cg = torch.tensor(0.0, device=lp.device)

    total_loss = 1.5 * loss_pat + 1.2 * loss_gx + 1.2 * loss_gy + 0.5 * loss_ang + 0.2 * loss_frq + 0.4 * loss_cg

    with torch.no_grad():
        pred_pat = lp.argmax(dim=-1)
        pred_gx = lx.argmax(dim=-1)
        pred_gy = ly.argmax(dim=-1)
        pred_ang = la.argmax(dim=-1)

        pat_acc = float((pred_pat == pat_gt).float().mean().item())
        top3 = lp.topk(3, dim=-1).indices
        pat_top3 = float((top3 == pat_gt.unsqueeze(-1)).any(dim=-1).float().mean().item())
        xy_l1_k = float(((pred_gx - gx_gt).abs().float() + (pred_gy - gy_gt).abs().float()).mean().item() * (GRID_STEP / 1000.0))

        # Circular angle accuracy within +/-1 bin (+/-15 deg)
        da = (pred_ang - ang_gt).abs()
        da = torch.minimum(da, ANGLE_BINS - da)
        ang_acc15 = float((da <= 1).float().mean().item())

        pred_chord = torch.zeros_like(pred_pat, dtype=torch.bool)
        for pid in CHORD_PAT_SET:
            pred_chord |= (pred_pat == pid)
        tp_c = int((pred_chord & is_chord).sum().item())
        fp_c = int((pred_chord & ~is_chord).sum().item())
        fn_c = int((~pred_chord & is_chord).sum().item())

        gt_slide = torch.zeros_like(pat_gt, dtype=torch.bool)
        pred_slide = torch.zeros_like(pred_pat, dtype=torch.bool)
        for pid in SLIDE_PAT_SET:
            gt_slide |= (pat_gt == pid)
            pred_slide |= (pred_pat == pid)
        tp_s = int((pred_slide & gt_slide).sum().item())
        fp_s = int((pred_slide & ~gt_slide).sum().item())
        fn_s = int((~pred_slide & gt_slide).sum().item())

    return total_loss, {
        "n": int(m.sum().item()),
        "loss": float(total_loss.item()),
        "loss_pat": float(loss_pat.item()),
        "pat_acc": pat_acc,
        "pat_top3": pat_top3,
        "xy_l1_k": xy_l1_k,
        "ang_acc15": ang_acc15,
        "tp_c": tp_c, "fp_c": fp_c, "fn_c": fn_c,
        "tp_s": tp_s, "fp_s": fp_s, "fn_s": fn_s,
    }


@torch.no_grad()
def evaluate_val(
    model: SegaLayoutTransformer,
    val_charts: list[dict[str, Any]],
    device: torch.device,
    amp_dtype: torch.dtype,
    seq_len: int = 128,
) -> dict[str, float]:
    model.eval()
    # Evaluate all non-overlapping 128-event windows of every held-out T0 val chart!
    tot_n = 0
    sums = {k: 0.0 for k in ("loss", "loss_pat", "pat_acc", "pat_top3", "xy_l1_k", "ang_acc15")}
    tp_c = fp_c = fn_c = tp_s = fp_s = fn_s = 0

    for c in val_charts:
        n = len(c["hit_ms"])
        off_ms = float(c["hit_ms"][0]) if n else 0.0
        for st in range(0, n, seq_len):
            ed = min(n, st + seq_len)
            if ed - st < 8:
                continue
            L = ed - st
            x_feat = build_event_input_features(
                c["hit_ms"][st:ed], c["is_hold"][st:ed].astype(np.float32), c["audio_f"][st:ed].astype(np.float32),
                bpm=float(c["bpm"]), dur_s=float(c["dur_s"]), diff=str(c["diff"]), offset_ms=off_ms,
            )
            batch = {
                "x_feat": torch.from_numpy(x_feat).unsqueeze(0).to(device),
                "pat": torch.from_numpy(c["pat_id"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "gx": torch.from_numpy(c["gx"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "gy": torch.from_numpy(c["gy"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "ang": torch.from_numpy(c["ang_bin"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "frq": torch.from_numpy(c["frq_cls"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "cgeom": torch.from_numpy(c["c_geom"][st:ed].astype(np.int64)).unsqueeze(0).to(device),
                "valid": torch.ones((1, L), dtype=torch.bool, device=device),
            }
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    batch["x_feat"], batch["pat"], batch["gx"], batch["gy"],
                    batch["ang"], batch["frq"], batch["cgeom"], pad_mask=None,
                )
                _, m = compute_loss_and_metrics(out, batch)
            w = m["n"]
            tot_n += w
            for k in sums:
                sums[k] += m[k] * w
            tp_c += m["tp_c"]; fp_c += m["fp_c"]; fn_c += m["fn_c"]
            tp_s += m["tp_s"]; fp_s += m["fp_s"]; fn_s += m["fn_s"]

    res = {k: sums[k] / max(1, tot_n) for k in sums}
    res["chord_f1"] = (2 * tp_c) / max(1, 2 * tp_c + fp_c + fn_c)
    res["slide_f1"] = (2 * tp_s) / max(1, 2 * tp_s + fp_s + fn_s)
    res["n_events"] = tot_n
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Stage-2 SEGA Official T0 Layout Transformer.")
    parser.add_argument("--cache", type=Path, default=Path(r"./data/diva_v32_pack\t0_layout_cache.pt"))
    parser.add_argument("--val-split-file", type=Path, default=Path("diva_v32/checkpoints/rhythm_dual_v2/val_song_keys.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("diva_v32/checkpoints/layout_t0_v1"))
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--samples-per-chart", type=int, default=12)
    parser.add_argument("--d-model", type=int, default=384)
    parser.add_argument("--enc-layers", type=int, default=6)
    parser.add_argument("--dec-layers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    print(f"[Layout-T0] Device={device} dtype={amp_dtype}")

    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    all_charts: list[dict[str, Any]] = payload["charts"]

    val_keys = set(json.loads(args.val_split_file.read_text(encoding="utf-8"))) if args.val_split_file.is_file() else set()
    train_charts = [c for c in all_charts if c["song_key"] not in val_keys]
    val_charts = [c for c in all_charts if c["song_key"] in val_keys]
    if not val_charts:
        val_charts = all_charts[-32:]
        train_charts = all_charts[:-32]
    print(f"[Layout-T0] Charts: {len(train_charts)} train / {len(val_charts)} T0 val")

    train_ds = T0LayoutDataset(train_charts, seq_len=args.seq_len, samples_per_chart=args.samples_per_chart, augment=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True, drop_last=True)

    model_cfg = {
        "in_dim": IN_FEAT_DIM,
        "d_model": args.d_model,
        "nhead": 6,
        "enc_layers": args.enc_layers,
        "dec_layers": args.dec_layers,
        "dim_ff": args.d_model * 4,
        "dropout": 0.12,
        "max_len": args.seq_len,
    }
    model = SegaLayoutTransformer(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[Layout-T0] Model params: {n_params / 1e6:.2f}M | steps/epoch={len(train_loader)}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.02, betas=(0.9, 0.98))
    total_steps = max(1, len(train_loader) * args.epochs)
    warmup = int(total_steps * 0.06)

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / max(1, warmup)
        prog = float(step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    hist_path = args.out_dir / "train_history.jsonl"

    best_val_loss = 1e9
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        tr_loss = 0.0
        n_b = 0
        for batch in train_loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            pad_mask = ~batch["valid"]
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=(device.type == "cuda")):
                out = model(
                    batch["x_feat"], batch["pat"], batch["gx"], batch["gy"],
                    batch["ang"], batch["frq"], batch["cgeom"], pad_mask=pad_mask,
                )
                loss, _ = compute_loss_and_metrics(out, batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            tr_loss += float(loss.item())
            n_b += 1

        tr_loss /= max(1, n_b)
        vm = evaluate_val(model, val_charts, device, amp_dtype, seq_len=args.seq_len)
        tag = ""
        if vm["loss"] < best_val_loss:
            best_val_loss = vm["loss"]
            tag = " *BEST*"
            torch.save(
                {
                    "model_cfg": model_cfg,
                    "state_dict": model.state_dict(),
                    "epoch": epoch,
                    "val_metrics": vm,
                    "pattern_list": PATTERN_LIST,
                },
                args.out_dir / "best_layout_t0.pt",
            )
        with hist_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"epoch": epoch, "train_loss": tr_loss, **vm}) + "\n")
        if epoch <= 5 or epoch % 5 == 0 or tag:
            print(
                f"Ep {epoch:02d}/{args.epochs} | tr={tr_loss:.4f} val={vm['loss']:.4f} | "
                f"Pat={vm['pat_acc']*100:.1f}% (top3={vm['pat_top3']*100:.1f}%) | "
                f"ChordF1={vm['chord_f1']*100:.1f}% SlideF1={vm['slide_f1']*100:.1f}% | "
                f"XY_L1={vm['xy_l1_k']:.1f}k Ang15={vm['ang_acc15']*100:.1f}% | {time.time()-t0:.1f}s{tag}",
                flush=True,
            )

    print(f"[Done] Best Stage-2 SEGA T0 Layout model -> {args.out_dir / 'best_layout_t0.pt'} (val_loss={best_val_loss:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
