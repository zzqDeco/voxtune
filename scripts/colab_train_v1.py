#!/usr/bin/env python3
"""Turnkey Colab A100 end-to-end VoxTune v1 training, Zero-Sim eval, and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from voxtune.config import load_config
from voxtune.dataset import load_vocadito_benchmark
from voxtune.evaluate import ZeroSimEvaluator
from voxtune.export import export_onnx, load_model_from_checkpoint
from voxtune.train import train_pipeline


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab A100 VoxTune v1 runner")
    parser.add_argument("--config", default="configs/voxtune_v1.yaml")
    parser.add_argument("--corpus", required=True, help="Stage 1 De-Sim .npz shards directory")
    parser.add_argument("--stage2-corpus", default=None, help="Stage 2 unpaired real .npz shards directory")
    parser.add_argument("--vocadito", default=None, help="Path to vocadito benchmark root")
    parser.add_argument("--out", default="runs/voxtune_v1")
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    print("=== [1/3] Training VoxTune (Stage 1 + Stage 2) ===")
    summary = train_pipeline(
        cfg=cfg,
        corpus_dir=args.corpus,
        out_dir=out,
        stage2_dir=args.stage2_corpus,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
    )
    print(f"Params: {summary['n_params']:,} | Best Stage 1 loss: {summary['best_loss']:.4f}")

    ckpt_path = out / "stage2_last.pt" if (out / "stage2_last.pt").exists() else out / "best.pt"

    if args.vocadito and Path(args.vocadito).exists():
        print("=== [2/3] Running Zero-Sim Benchmark (vocadito) ===")
        model = load_model_from_checkpoint(cfg, ckpt_path, use_ema=True)
        tracks = load_vocadito_benchmark(args.vocadito, cfg.audio.sample_rate, cfg.audio.hop_length)
        report = ZeroSimEvaluator(cfg.eval, cfg.audio.window_frames).evaluate_tracks(model, tracks)
        (out / "zero_sim_report.json").write_text(json.dumps(report.to_dict(), indent=2), encoding="utf-8")
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print("=== [2/3] Skipping vocadito Zero-Sim benchmark (--vocadito not supplied) ===")

    print("=== [3/3] Exporting static ONNX (opset 17) + voxtune_config.json ===")
    export_res = export_onnx(cfg, out_dir=out / "export", checkpoint_path=ckpt_path, use_ema=True)
    print(json.dumps(export_res, indent=2))


if __name__ == "__main__":
    main()
