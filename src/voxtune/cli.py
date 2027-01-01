"""VoxTune CLI: `python -m voxtune {build-corpus,train,eval,export}`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from voxtune.config import load_config
from voxtune.dataset import generate_synthetic_shard, load_vocadito_benchmark
from voxtune.evaluate import ZeroSimEvaluator
from voxtune.export import export_onnx, load_model_from_checkpoint
from voxtune.train import train_pipeline


def _cmd_build_corpus(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    for i in range(args.synthetic_shards):
        generate_synthetic_shard(out / f"synth_{i:04d}.npz", n_frames=args.window_frames, seed=args.seed + i)
    print(json.dumps({"corpus_dir": str(out), "shards_written": args.synthetic_shards}))


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    summary = train_pipeline(
        cfg=cfg,
        corpus_dir=args.corpus,
        val_dir=args.val_corpus,
        stage2_dir=args.stage2_corpus,
        studio_clean_dir=args.studio_clean_eval,
        drive_ckpt_dir=args.drive_ckpt_dir,
        out_dir=args.out,
        device=args.device,
        stage1_epochs=args.stage1_epochs,
        stage2_epochs=args.stage2_epochs,
        num_workers=args.num_workers,
        init_from=args.init_from,
    )
    print(json.dumps({"out_dir": args.out, "n_params": summary["n_params"], "best_loss": summary["best_loss"]}))


def _cmd_eval(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    model = load_model_from_checkpoint(cfg, args.checkpoint)
    tracks = load_vocadito_benchmark(args.data, cfg.audio.sample_rate, cfg.audio.hop_length)
    evaluator = ZeroSimEvaluator(cfg.eval, window_frames=cfg.audio.window_frames)
    report = evaluator.evaluate_tracks(model, tracks, device=args.device or "cpu")
    print(json.dumps(report.to_dict(), indent=2))


def _cmd_export(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    result = export_onnx(
        cfg=cfg,
        out_dir=args.out,
        checkpoint_path=args.checkpoint,
        opset_version=args.opset,
    )
    print(json.dumps(result, indent=2))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="voxtune", description="VoxTune neural expressive pitch correction")
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build-corpus", help="Build compact 100 Hz De-Sim corpus shards")
    p_build.add_argument("--output", required=True)
    p_build.add_argument("--synthetic-shards", type=int, default=8)
    p_build.add_argument("--window-frames", type=int, default=1000)
    p_build.add_argument("--seed", type=int, default=42)
    p_build.set_defaults(func=_cmd_build_corpus)

    p_train = sub.add_parser("train", help="Run 2-stage VoxTune training")
    p_train.add_argument("--config", required=True)
    p_train.add_argument("--corpus", required=True)
    p_train.add_argument("--val-corpus", default=None)
    p_train.add_argument("--stage2-corpus", default=None)
    p_train.add_argument("--studio-clean-eval", default=None)
    p_train.add_argument("--drive-ckpt-dir", default=None)
    p_train.add_argument("--out", required=True)
    p_train.add_argument("--device", default=None)
    p_train.add_argument("--stage1-epochs", type=int, default=None)
    p_train.add_argument("--stage2-epochs", type=int, default=None)
    p_train.add_argument("--num-workers", type=int, default=0)
    p_train.add_argument("--init-from", default=None)
    p_train.set_defaults(func=_cmd_train)

    p_eval = sub.add_parser("eval", help="Run Zero-Sim benchmark")
    p_eval.add_argument("--config", required=True)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--data", required=True)
    p_eval.add_argument("--device", default=None)
    p_eval.set_defaults(func=_cmd_eval)

    p_exp = sub.add_parser("export", help="Export static ONNX + voxtune_config.json")
    p_exp.add_argument("--config", required=True)
    p_exp.add_argument("--checkpoint", default=None)
    p_exp.add_argument("--out", required=True)
    p_exp.add_argument("--opset", type=int, default=17)
    p_exp.set_defaults(func=_cmd_export)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
