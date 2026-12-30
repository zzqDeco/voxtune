#!/usr/bin/env python3
"""Turnkey Colab A100 end-to-end VoxTune v1 training, Zero-Sim eval, and ONNX export."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from voxtune.config import load_config
from voxtune.dataset import load_studio_clean_eval_shards, load_vocadito_benchmark
from voxtune.evaluate import ZeroSimEvaluator
from voxtune.export import export_onnx, load_model_from_checkpoint
from voxtune.train import train_pipeline


def _resolve_vocadito_root(raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    p = Path(raw_path)
    if (p / "Audio").is_dir():
        return p
    if (p / "vocadito" / "Audio").is_dir():
        return p / "vocadito"
    return None


def _write_markdown_report(out_path: Path, winner_label: str, reports: dict[str, dict]) -> None:
    lines = [
        "# VoxTune Zero-Sim Benchmark Report",
        "",
        f"**Selected Winner:** `{winner_label}`",
        "",
        "| Checkpoint | Note-Center MAE (Before -> After c) | Frame MAE (Nat / Hard c) | Onset F1 | Vib Keep (Nat / Hard) | Wrong Snap | Studio Harm (c) | Gate (< 4.0c) |",
        "|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for name, r in reports.items():
        nc_b = float(r.get("note_center_mae_before", 0.0))
        nc_a = float(r.get("note_center_mae_after", 0.0))
        h_mae = float(r.get("hard_cents_mae_after", r["cents_mae_after"]))
        h_vib = float(r.get("hard_vibrato_retention_ratio", 1.0))
        lines.append(
            f"| `{name}` | {nc_b:.2f} -> {nc_a:.2f} | "
            f"{r['cents_mae_after']:.2f} / {h_mae:.2f} | "
            f"{r['note_onset_f1']:.3f} | "
            f"{r['vibrato_band_retention_ratio']:.3f} / {h_vib:.3f} | "
            f"{r['wrong_semitone_snap_rate']:.4f} | {r['intune_harm_median_cents']:.2f} | "
            f"{'PASS' if r['passed_intune_harm_gate'] else 'FAIL'} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab A100 VoxTune v1 runner")
    parser.add_argument("--config", default="configs/voxtune_v1.yaml")
    parser.add_argument("--corpus", required=True, help="Stage 1 train De-Sim .npz shards directory")
    parser.add_argument("--val-corpus", default=None, help="Stage 1 held-out val .npz shards directory")
    parser.add_argument("--stage2-corpus", default=None, help="Stage 2 unpaired real .npz shards directory")
    parser.add_argument("--studio-clean-eval", default=None, help="Clean studio eval .npz shards directory")
    parser.add_argument("--vocadito", default=None, help="Path to vocadito benchmark root")
    parser.add_argument("--out", default="runs/voxtune_v1")
    parser.add_argument("--drive-ckpt-dir", default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Training VoxTune (Stage 1 + Harm-Gated Stage 2 Replay) ===", flush=True)
    summary = train_pipeline(
        cfg=cfg,
        corpus_dir=args.corpus,
        val_dir=args.val_corpus,
        stage2_dir=args.stage2_corpus,
        studio_clean_dir=args.studio_clean_eval,
        drive_ckpt_dir=args.drive_ckpt_dir,
        out_dir=out,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        num_workers=args.num_workers,
    )
    print(
        f"Params: {summary['n_params']:,} | Best S1: {summary['best_s1_val_loss']:.4f} | "
        f"Best S2: {summary['best_s2_val_loss']:.4f}",
        flush=True,
    )

    candidates: list[tuple[str, Path]] = []
    for name in ("best_stage1", "stage1_last", "stage2_best"):
        p = out / f"{name}.pt"
        if p.is_file():
            candidates.append((name, p))
    if not candidates and (out / "best.pt").is_file():
        candidates.append(("best", out / "best.pt"))

    voc_root = _resolve_vocadito_root(args.vocadito)
    clean_tracks = (
        load_studio_clean_eval_shards(args.studio_clean_eval) if args.studio_clean_eval else []
    )
    winner_name, winner_path = candidates[0]

    if voc_root is not None:
        print(f"=== [2/3] Running Zero-Sim Benchmark (vocadito={voc_root}, clean={len(clean_tracks)}) ===", flush=True)
        tracks = load_vocadito_benchmark(voc_root, cfg.audio.sample_rate, cfg.audio.hop_length)
        evaluator = ZeroSimEvaluator(cfg.eval, cfg.audio.window_frames)
        reports: dict[str, dict] = {}
        for name, ckpt_p in candidates:
            model = load_model_from_checkpoint(cfg, ckpt_p, use_ema=True)
            rep = evaluator.evaluate_tracks(model, tracks, studio_clean_tracks=clean_tracks)
            reports[name] = rep.to_dict()

        # Select candidate passing harm gate with lowest weighted note-center + frame MAE
        passing = [(n, p) for n, p in candidates if reports[n]["passed_intune_harm_gate"]]
        pool = passing if passing else candidates

        def _score_candidate(pair: tuple[str, Path]) -> float:
            rep_d = reports[pair[0]]
            nc = float(rep_d.get("note_center_mae_after", 0.0))
            fr = float(rep_d["cents_mae_after"])
            return (0.65 * nc + 0.35 * fr) if nc > 0.0 else fr

        winner_name, winner_path = min(pool, key=_score_candidate)
        if winner_path != out / "best.pt":
            shutil.copy2(winner_path, out / "best.pt")

        report_payload = {
            "winner": winner_name,
            "candidates": reports,
            **reports[winner_name],
        }
        (out / "zero_sim_report.json").write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
        _write_markdown_report(out / "zero_sim_report.md", winner_name, reports)
        print(json.dumps(report_payload, indent=2), flush=True)
    else:
        print("=== [2/3] Skipping vocadito Zero-Sim benchmark (--vocadito not supplied) ===", flush=True)

    print(f"=== [3/3] Exporting static ONNX (opset 17) + voxtune_config.json from {winner_name} ===", flush=True)
    export_res = export_onnx(cfg, out_dir=out / "export", checkpoint_path=out / "best.pt", use_ema=True)
    print(json.dumps(export_res, indent=2), flush=True)


if __name__ == "__main__":
    main()
