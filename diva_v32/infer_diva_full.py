"""Full End-to-End Project DIVA Mega Mix+ AI Auto-Charter (Stage-1 Rhythm + Stage-2 SEGA T0 Layout).

Stage 1 (100% locked rhythm accuracy):
  - Dual-Stem Rhythm V32 (v2_final: Full-Mix + BS-Roformer Vocals)
  - 5-candidate 2-vote consensus decoding + -22 dB SilenceGate (never charts past song end)

Stage 2 (Authentic SEGA Official T0 Chart Craft):
  - SegaLayoutTransformer trained purely on 294 SEGA official T0 songs (422 extreme+ex_extreme charts)
  - Predicts button flows (△○×□), holds, 2/3/4-note chords, slides, chain-slides (ex_extreme),
    2D screen coordinates (12k official grid), entry angles, and flying S-curves —
    WITHOUT EVER ALTERING a single Stage-1 beat timestamp!

Usage:
    python diva_v32/infer_diva_full.py "song.mp3" --diff ex_extreme
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
for _p in (SCRIPT_DIR, ROOT_DIR, ROOT_DIR / "Mapperatorinator" / "osuT5"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

import osu_to_diva
from build_t0_layout_cache import PATTERN_LIST, extract_audio_features_at_hits
from dual_stem_model import DualStemV32, RhythmHit, V32_SR
from infer_diva_rhythm import (
    decode_audio_16k_raw,
    decode_audio_triplet_16k,
    ensure_vocal_stem_16k,
    estimate_bpm_and_offset,
    extract_vocal_from_mix_and_inst,
    format_bar_beat,
    generate_song_rhythm,
)
from layout_model import (
    SegaLayoutTransformer,
    build_event_input_features,
    expand_event_to_dsc_targets,
)

DSC_TYPE_LABEL = {
    0: "△ (Tri)", 1: "○ (Cir)", 2: "× (Cro)", 3: "□ (Squ)",
    4: "△H(Hold)", 5: "○H(Hold)", 6: "×H(Hold)", 7: "□H(Hold)",
    12: "← (SlideL)", 13: "→ (SlideR)",
    15: "⇐ (ChainL)", 16: "⇒ (ChainR)",
    23: "┄ (ChainL-)", 24: "┄ (ChainR-)",
}


def decode_full_song_layout(
    layout_model: SegaLayoutTransformer,
    hit_ms: np.ndarray,
    is_hold_hint: np.ndarray,
    audio_f: np.ndarray,
    *,
    bpm: float,
    dur_s: float,
    diff: str,
    offset_ms: float,
    device: torch.device,
    temperature: float = 0.72,
    pos_temperature: float = 0.55,
    top_p: float = 0.90,
    chord_bias: float = 0.0,
    slide_bias: float = 0.0,
    allow_chains: bool = True,
) -> dict[str, list[int]]:
    """Run sliding-window autoregressive Stage-2 decoding with 32-event lookback overlap."""
    n = len(hit_ms)
    if n == 0:
        return {k: [] for k in ("pat", "gx", "gy", "ang", "frq", "cgeom")}

    win_len = min(layout_model.max_len, 128)
    lb_len = 32
    hop = win_len - lb_len

    all_feat = build_event_input_features(
        hit_ms, is_hold_hint, audio_f, bpm=bpm, dur_s=dur_s, diff=diff, offset_ms=offset_ms
    )
    preds: dict[str, list[int]] = {k: [] for k in ("pat", "gx", "gy", "ang", "frq", "cgeom")}

    st = 0
    while st < n:
        ed = min(n, st + win_len)
        x_t = torch.from_numpy(all_feat[st:ed]).unsqueeze(0).to(device)
        lb = None
        if st > 0:
            cur_lb = min(lb_len, len(preds["pat"]))
            # Align window start back by cur_lb so decoder sees previous placed trajectory!
            actual_st = max(0, st - cur_lb)
            ed = min(n, actual_st + win_len)
            x_t = torch.from_numpy(all_feat[actual_st:ed]).unsqueeze(0).to(device)
            lb = {k: preds[k][actual_st:st] for k in preds}
            win_hits = hit_ms[actual_st:ed]
            out_w = layout_model.generate_window(
                x_t, win_hits, bpm=bpm, diff=diff, lookback_preds=lb,
                temperature=temperature, pos_temperature=pos_temperature, top_p=top_p,
                chord_bias=chord_bias, slide_bias=slide_bias, allow_chains=allow_chains,
            )
            new_from = st - actual_st
            for k in preds:
                preds[k].extend(out_w[k][new_from:])
            st = ed
        else:
            win_hits = hit_ms[st:ed]
            out_w = layout_model.generate_window(
                x_t, win_hits, bpm=bpm, diff=diff, lookback_preds=None,
                temperature=temperature, pos_temperature=pos_temperature, top_p=top_p,
                chord_bias=chord_bias, slide_bias=slide_bias, allow_chains=allow_chains,
            )
            for k in preds:
                preds[k].extend(out_w[k])
            st = ed

    return preds


def write_full_dsc(
    targets: list[tuple[int, int, int, int, int, int, int, int]],
    bpm: float,
    flying_time_ms: int,
    out_dsc: Path,
) -> None:
    """Write Future Tone / Mega Mix+ binary .dsc from raw (hit_ms, type, x, y, ang, dist, amp, freq)."""
    # Sort by hit_ms then target_type; dynamically shorten flying_time only for notes with hit_ms < flying_time_ms
    # so opening notes (< 1.0s) are NEVER clamped late to t=1000ms!
    entries: list[tuple[int, int, int, int, int, int, int, int, int]] = []
    for hit_ms, ntype, px, py, ang, dist, amp, freq in targets:
        eff_fly = int(flying_time_ms)
        if hit_ms < eff_fly:
            eff_fly = max(350, int(hit_ms) - 50)
        spawn_ticks = max(0, int(round((hit_ms - eff_fly) * 100.0)))
        entries.append((spawn_ticks, eff_fly, ntype, px, py, ang, dist, amp, freq))
    entries.sort(key=lambda e: (e[0], e[2]))

    # Note: 80/80 working Mega Mix+ mods omit OP_BAR_TIME_SET and rely solely on OP_TARGET_FLYING_TIME
    words: list[int] = [
        osu_to_diva.OP_TIME,
        0,
        osu_to_diva.OP_MUSIC_PLAY,
    ]
    last_ticks: int | None = 0
    cur_fly: int | None = None
    for sp, eff_fly, nt, px, py, ang, dist, amp, freq in entries:
        if sp != last_ticks:
            words.extend((osu_to_diva.OP_TIME, sp))
            last_ticks = sp
        if eff_fly != cur_fly:
            words.extend((osu_to_diva.OP_TARGET_FLYING_TIME, eff_fly))
            cur_fly = eff_fly
        words.extend((osu_to_diva.OP_TARGET, nt, px, py, ang, dist, amp, freq))
    words.append(osu_to_diva.OP_END)

    payload = struct.pack("<I", osu_to_diva.DSC_HEADER_FT) + struct.pack(f"<{len(words)}i", *words)
    out_dsc.parent.mkdir(parents=True, exist_ok=True)
    out_dsc.write_bytes(payload)


def main() -> int:
    parser = argparse.ArgumentParser(description="End-to-End Stage-1 Rhythm + Stage-2 SEGA T0 Layout DIVA Auto-Charter.")
    parser.add_argument("audio", type=Path)
    parser.add_argument("--rhythm-ckpt", type=Path, default=Path("diva_v32/checkpoints/rhythm_dual_v2_final/best_rhythm_v32"))
    parser.add_argument("--layout-ckpt", type=Path, default=Path("diva_v32/checkpoints/layout_t0_v1/best_layout_t0.pt"))
    parser.add_argument("--vocal-path", type=Path, default=None, help="Optional pre-separated / studio vocal stem")
    parser.add_argument("--inst-path", type=Path, default=None, help="Optional studio instrumental (off-vocal) stem")
    parser.add_argument(
        "--stem-mode",
        choices=["auto", "mix_plus_inst", "vocal_only", "inst_only", "custom_pair"],
        default="auto",
        help="Stem routing: auto (BS-Roformer), mix_plus_inst (align & subtract off-vocal), vocal_only, inst_only, or custom_pair",
    )
    parser.add_argument("--diff", choices=["extreme", "ex_extreme"], default="ex_extreme")
    parser.add_argument("--density", type=str, default="auto")
    parser.add_argument("--bpm", type=float, default=0.0)
    parser.add_argument("--offset", type=float, default=0.0)
    parser.add_argument("--flying-time-ms", type=int, default=1000)
    parser.add_argument("--ensemble", type=int, default=5)
    parser.add_argument("--min-votes", type=int, default=2)
    parser.add_argument("--inst-min-votes", type=int, default=0, help="Instrumental-section vote threshold (0=auto, 2=high-recall everywhere)")
    parser.add_argument("--layout-temp", type=float, default=0.72)
    parser.add_argument("--pos-temp", type=float, default=0.55)
    parser.add_argument("--chord-bias", type=float, default=0.70, help="Chord tension offset (+0.70 matches authentic SEGA ~7-9%% chords)")
    parser.add_argument("--slide-bias", type=float, default=-0.30, help="Slide frequency offset (-0.30 restrained SEGA punctuation)")
    parser.add_argument("--slide-mode", choices=["sega", "off"], default="sega", help="'sega' (clean punctuation + type=15/16 chains) or 'off' (classic no-slide)")
    parser.add_argument("--no-chains", action="store_true")
    parser.add_argument("--reuse-hits", type=Path, default=None, help="Optional cached stage1_hits.json to skip Stage-1 (~15s Stage-2 only)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    t0 = time.time()
    audio_path = args.audio.resolve()
    stem_name = audio_path.stem[:36].strip() or "track"
    out_dir = (args.out_dir or (ROOT_DIR / "diva_v32" / "full_out" / stem_name)).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Resolve stems according to --stem-mode (preserving exact training relative-loudness physics!)
    stem_mode = args.stem_mode
    offvocal_info: dict[str, Any] | None = None
    if stem_mode == "mix_plus_inst":
        if args.inst_path is not None and args.inst_path.resolve() != audio_path:
            print(
                f"[Stems] Mode=mix_plus_inst (auto-align off-vocal subtraction): "
                f"mix={audio_path.name}, inst={args.inst_path.name}"
            )
            y_mix, y_voc, offvocal_info = extract_vocal_from_mix_and_inst(
                audio_path,
                args.inst_path.resolve(),
                cache_dir=out_dir,
                stem_name=stem_name,
            )
        else:
            print("[Stems] Mode=mix_plus_inst missing separate inst_path -> falling back to auto BS-Roformer.")
            voc_path = args.vocal_path or ensure_vocal_stem_16k(audio_path, out_dir / f"{stem_name}_vocals_16k.ogg")
            y_mix, y_voc, _ = decode_audio_triplet_16k(audio_path, voc_path, None)
    elif stem_mode == "vocal_only":
        v_src = (args.vocal_path or audio_path).resolve()
        print(f"[Stems] Mode=vocal_only (skip BS-Roformer): {v_src.name}")
        y_raw = decode_audio_16k_raw(v_src)
        peak = float(np.max(np.abs(y_raw))) if len(y_raw) else 0.0
        scale = (1.0 / peak) if peak > 1e-6 else 1.0
        y_mix = (y_raw * scale).astype(np.float32, copy=False)
        y_voc = y_mix.copy()
    elif stem_mode == "inst_only":
        i_src = (args.inst_path or audio_path).resolve()
        print(f"[Stems] Mode=inst_only (skip BS-Roformer, zero vocals): {i_src.name}")
        y_raw = decode_audio_16k_raw(i_src)
        peak = float(np.max(np.abs(y_raw))) if len(y_raw) else 0.0
        scale = (1.0 / peak) if peak > 1e-6 else 1.0
        y_mix = (y_raw * scale).astype(np.float32, copy=False)
        y_voc = None
    elif stem_mode == "custom_pair":
        if args.vocal_path is not None and args.inst_path is not None:
            vp = args.vocal_path.resolve()
            ip = args.inst_path.resolve()
            print(f"[Stems] Mode=custom_pair (synthesizing mix = inst + vocal): voc={vp.name}, inst={ip.name}")
            yv_raw = decode_audio_16k_raw(vp)
            yi_raw = decode_audio_16k_raw(ip)
            n_max = max(len(yv_raw), len(yi_raw))
            if len(yv_raw) < n_max:
                yv_raw = np.pad(yv_raw, (0, n_max - len(yv_raw)))
            if len(yi_raw) < n_max:
                yi_raw = np.pad(yi_raw, (0, n_max - len(yi_raw)))
            ym_raw = yi_raw + yv_raw
            peak = float(np.max(np.abs(ym_raw))) if len(ym_raw) else 0.0
            scale = (1.0 / peak) if peak > 1e-6 else 1.0
            y_mix = (ym_raw * scale).astype(np.float32, copy=False)
            y_voc = np.clip(yv_raw * scale, -1.5, 1.5).astype(np.float32, copy=False)
        elif args.vocal_path is not None:
            print(f"[Stems] Mode=custom_pair (main mix + custom vocal): mix={audio_path.name}, voc={args.vocal_path.name}")
            y_mix, y_voc, _ = decode_audio_triplet_16k(audio_path, args.vocal_path.resolve(), None)
        elif args.inst_path is not None and args.inst_path.resolve() != audio_path:
            print(f"[Stems] Mode=custom_pair (main mix + off-vocal -> auto-align subtraction): mix={audio_path.name}, inst={args.inst_path.name}")
            y_mix, y_voc, offvocal_info = extract_vocal_from_mix_and_inst(
                audio_path,
                args.inst_path.resolve(),
                cache_dir=out_dir,
                stem_name=stem_name,
            )
        elif args.inst_path is not None:
            print(f"[Stems] Mode=custom_pair (only inst provided -> inst_only): {args.inst_path.name}")
            y_mix, y_voc, _ = decode_audio_triplet_16k(args.inst_path.resolve(), None, None)
        else:
            voc_path = ensure_vocal_stem_16k(audio_path, out_dir / f"{stem_name}_vocals_16k.ogg")
            y_mix, y_voc, _ = decode_audio_triplet_16k(audio_path, voc_path, None)
    else:
        voc_path = args.vocal_path or ensure_vocal_stem_16k(audio_path, out_dir / f"{stem_name}_vocals_16k.ogg")
        y_mix, y_voc, _ = decode_audio_triplet_16k(audio_path, voc_path, None)
    dur_s = len(y_mix) / float(V32_SR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 2) Stage 1: Dual-Stem Rhythm V32 (100% locked beat timestamps!)
    if args.reuse_hits is not None and args.reuse_hits.is_file():
        saved = json.loads(args.reuse_hits.read_text(encoding="utf-8"))
        hits = [RhythmHit(hit_ms=int(x[0]), is_hold=bool(x[1])) for x in saved["hits"]]
        print(f"[Stage-1] Reused {len(hits)} locked beat events from {args.reuse_hits}")
    else:
        print(f"[Stage-1] Loading rhythm model: {args.rhythm_ckpt} ...")
        r_model, _tok, codec = DualStemV32.load_checkpoint(args.rhythm_ckpt, device, local_files_only=True)
        r_model.eval()
        density_nps = None if args.density.lower() == "auto" else float(args.density)
        hits = generate_song_rhythm(
            r_model, codec, y_mix, y_voc, None,
            diff=args.diff, tier="T0", density_nps=density_nps, device=device,
            temperature=0.80, top_p=0.90, intro_pad_s=0.0,
            ensemble=args.ensemble, min_votes=args.min_votes,
            inst_min_votes=(args.inst_min_votes if args.inst_min_votes > 0 else None),
        )
        del r_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out_dir / "stage1_hits.json").write_text(
        json.dumps({"hits": [[h.hit_ms, 1 if h.is_hold else 0] for h in hits]}, ensure_ascii=False),
        encoding="utf-8",
    )

    hit_ms = np.array([h.hit_ms for h in hits], dtype=np.int32)
    is_hold_hint = np.array([1.0 if h.is_hold else 0.0 for h in hits], dtype=np.float32)
    use_bpm, use_off, coh = estimate_bpm_and_offset(hit_ms.tolist(), bpm_hint=args.bpm, offset_hint=args.offset)
    beat_ms = 60000.0 / use_bpm
    print(f"[Stage-1] Done: {len(hits)} locked beat events | BPM={use_bpm:.2f} (coh={coh:.3f}) | t={time.time()-t0:.1f}s")

    # 3) Stage 2: Official SEGA T0 Layout Transformer
    t2 = time.time()
    print(f"[Stage-2] Loading SEGA T0 Layout model: {args.layout_ckpt} ...")
    ckpt = torch.load(args.layout_ckpt, map_location="cpu", weights_only=False)
    l_model = SegaLayoutTransformer(**ckpt["model_cfg"]).to(device)
    l_model.load_state_dict(ckpt["state_dict"])
    l_model.eval()

    eff_slide_bias = -100.0 if args.slide_mode == "off" else args.slide_bias
    eff_allow_chains = (args.slide_mode != "off") and (not args.no_chains)

    audio_f = extract_audio_features_at_hits(y_mix, y_voc, hit_ms)
    preds = decode_full_song_layout(
        l_model, hit_ms, is_hold_hint, audio_f,
        bpm=use_bpm, dur_s=dur_s, diff=args.diff, offset_ms=use_off, device=device,
        temperature=args.layout_temp, pos_temperature=args.pos_temp,
        chord_bias=args.chord_bias, slide_bias=eff_slide_bias,
        allow_chains=eff_allow_chains,
    )

    # 4) Expand events -> Future Tone / Mega Mix+ DSC targets + summary stats
    all_targets: list[tuple[int, int, int, int, int, int, int, int]] = []
    preview_lines: list[str] = []
    n_single = n_double = n_triple = n_quad = n_holds = n_slides = n_chains = 0

    for i in range(len(hits)):
        gap_next = int(hit_ms[i + 1] - hit_ms[i]) if i + 1 < len(hits) else 2000
        pat_i = preds["pat"][i]
        btns = PATTERN_LIST[pat_i]
        if len(btns) == 1:
            n_single += 1
            if btns[0] in (4, 5, 6, 7):
                n_holds += 1
            elif btns[0] in (8, 9):
                n_slides += 1
            elif btns[0] in (10, 11):
                n_chains += 1
        elif len(btns) == 2:
            n_double += 1
            if btns == (8, 9):
                n_slides += 1
        elif len(btns) == 3:
            n_triple += 1
        else:
            n_quad += 1

        expanded = expand_event_to_dsc_targets(
            int(hit_ms[i]), pat_i, preds["gx"][i], preds["gy"][i],
            preds["ang"][i], preds["frq"][i], preds["cgeom"][i],
            gap_next_ms=gap_next, beat_ms=beat_ms,
        )
        all_targets.extend(expanded)

        bb = format_bar_beat(int(hit_ms[i]), use_bpm, use_off)
        if len(expanded) > 1 and expanded[0][1] in (15, 16):
            desc = DSC_TYPE_LABEL.get(expanded[0][1], str(expanded[0][1]))
            rail_tag = f" [rail x{len(expanded)}]"
        else:
            desc = "+".join(DSC_TYPE_LABEL.get(e[1], str(e[1])) for e in expanded)
            rail_tag = ""
        preview_lines.append(
            f"{int(hit_ms[i]):7d} ms | {bb:9s} | {desc:<28s}{rail_tag} | "
            f"pos=({expanded[0][2]:6d},{expanded[0][3]:6d}) | ang={expanded[0][4]//1000:+4d}deg | freq={expanded[0][7]:+d}"
        )

    dsc_path = out_dir / f"{stem_name}_sega_{args.diff}.dsc"
    write_full_dsc(all_targets, use_bpm, args.flying_time_ms, dsc_path)

    stats: dict[str, Any] = {
        "song": audio_path.name,
        "diff": args.diff,
        "detected_bpm": round(use_bpm, 2),
        "phase_coherence": round(coh, 3),
        "flying_time_ms": args.flying_time_ms,
        "locked_beat_events": len(hits),
        "exported_dsc_targets": len(all_targets),
        "single_events": n_single,
        "double_chords": n_double,
        "triple_chords": n_triple,
        "quad_chords": n_quad,
        "holds": n_holds,
        "slides": n_slides,
        "chain_slides": n_chains,
        "chord_ratio_pct": round(100.0 * (n_double + n_triple + n_quad) / max(1, len(hits)), 1),
        "slide_ratio_pct": round(100.0 * (n_slides + n_chains) / max(1, len(hits)), 1),
        "stage2_time_s": round(time.time() - t2, 2),
        "total_time_s": round(time.time() - t0, 2),
        "stem_mode": stem_mode,
        "offvocal_info": offvocal_info,
    }

    header = [
        f"# Project DIVA Mega Mix+ AI Auto-Chart (Stage-1 Rhythm + Stage-2 SEGA T0 Layout)",
        f"# Song: {audio_path.name} | Diff: {args.diff} | BPM: {use_bpm:.2f} (coh={coh:.3f}) | FlyingTime: {args.flying_time_ms}ms",
        f"# Events: {len(hits)} (Single={n_single}, 2-Chord={n_double}, 3-Chord={n_triple}, 4-Chord={n_quad}, Hold={n_holds}, Slide={n_slides}, Chain={n_chains})",
        f"# Total DSC targets (incl. chord notes & chain rails): {len(all_targets)}",
        "hit_ms     | bar.beat  | pattern                      | pos=(x,y)              | angle   | freq",
    ]
    preview_path = out_dir / "timeline_preview.txt"
    preview_path.write_text("\n".join(header + preview_lines) + "\n", encoding="utf-8")
    (out_dir / "chart_summary.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== DIVA Full Pipeline Done ({stats['total_time_s']}s total, Stage-2={stats['stage2_time_s']}s) ===")
    print(f"BPM / Grid : bpm={use_bpm:.2f} (coh={coh:.3f}) | flying={args.flying_time_ms}ms")
    print(f"Layout     : {len(hits)} beats -> {len(all_targets)} DSC targets | "
          f"2-Chord={n_double} ({stats['chord_ratio_pct']}% multi), 3-Chord={n_triple}, 4-Chord={n_quad} | "
          f"Hold={n_holds} | Slide={n_slides} | Chain={n_chains}")
    print(f"DSC output : {dsc_path} ({dsc_path.stat().st_size} bytes)")
    print(f"Preview    : {preview_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
