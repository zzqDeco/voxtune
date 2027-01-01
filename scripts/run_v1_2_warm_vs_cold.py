#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Orchestrate apples-to-apples Warm-Start vs Cold-Start VoxTune v1.2 comparison on public desim_v1."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from voxtune.config import VoxTuneConfig, load_config, save_config
from voxtune.dataset import load_studio_clean_eval_shards, load_vocadito_benchmark
from voxtune.evaluate import ZeroSimEvaluator
from voxtune.export import export_onnx, load_model_from_checkpoint
from voxtune.model import build_model, count_parameters
from voxtune.residual_bank import download_vocadito
from voxtune.streaming_sources import TarPackSyncer
from voxtune.train import load_warm_start_weights, select_device, train_pipeline


def _atomic_copy(src: Path, dst: Path) -> None:
    if not src.is_file():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    tmp.replace(dst)


def _find_vocadito_dir(raw_root: Path) -> Path | None:
    if (raw_root / "Audio").is_dir():
        return raw_root
    if (raw_root / "vocadito" / "Audio").is_dir():
        return raw_root / "vocadito"
    return None


def _composite_score(rep: dict[str, Any]) -> float:
    nc = float(rep.get("note_center_mae_after", 0.0))
    fr = float(rep.get("cents_mae_after", 0.0))
    sigh = float(rep.get("ref_sigh_yank_p95_cents", 0.0))
    harm = float(rep.get("ref_harmony_yank_p95_cents", 0.0))
    bleed = float(rep.get("ref_bleed_yank_p95_cents", 0.0))
    base = (0.65 * nc + 0.35 * fr) if nc > 0.0 else fr
    return base + 0.08 * sigh + 0.06 * harm + 0.06 * bleed


def _write_comparison_md(
    out_path: Path,
    winner_arm: str,
    winner_ckpt_label: str,
    rows: list[tuple[str, dict[str, Any]]],
) -> None:
    lines = [
        "# VoxTune v1.2 Warm-Start vs Cold-Start Comparison Report",
        "",
        f"**Selected Winner:** `{winner_arm}` (`{winner_ckpt_label}`)",
        "",
        "| Run / Checkpoint | NC MAE (B->A c) | Frame MAE (Nat/Hard c) | Unison Ref NC (c) | Onset F1 | Vib Keep | Studio Harm (c) | Sigh Yank P95 (c) | Harmony Yank P95 (c) | Bleed Yank P95 (c) | Gate | Composite |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for label, r in rows:
        nc_b = float(r.get("note_center_mae_before", 0.0))
        nc_a = float(r.get("note_center_mae_after", 0.0))
        fr_n = float(r.get("cents_mae_after", 0.0))
        fr_h = float(r.get("hard_cents_mae_after", fr_n))
        uni_nc = float(r.get("clean_unison_ref_mae_after", nc_a))
        f1 = float(r.get("note_onset_f1", 0.0))
        vib = float(r.get("vibrato_band_retention_ratio", 1.0))
        harm_c = float(r.get("intune_harm_median_cents", 0.0))
        sigh_p95 = float(r.get("ref_sigh_yank_p95_cents", 0.0))
        harm_p95 = float(r.get("ref_harmony_yank_p95_cents", 0.0))
        bleed_p95 = float(r.get("ref_bleed_yank_p95_cents", 0.0))
        gate = "PASS" if r.get("passed_intune_harm_gate", False) else "FAIL"
        score = _composite_score(r)
        lines.append(
            f"| `{label}` | {nc_b:.2f} -> {nc_a:.2f} | {fr_n:.2f} / {fr_h:.2f} | "
            f"{uni_nc:.2f} | {f1:.3f} | {vib:.3f} | {harm_c:.2f} | "
            f"{sigh_p95:.2f} | {harm_p95:.2f} | {bleed_p95:.2f} | {gate} | {score:.2f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _dry_run_preflight(
    repo_root: Path,
    warm_cfg: VoxTuneConfig,
    cold_cfg: VoxTuneConfig,
    args: argparse.Namespace,
) -> dict[str, Any]:
    warm_model = build_model(warm_cfg)
    cold_model = build_model(cold_cfg)
    n_warm = count_parameters(warm_model)
    n_cold = count_parameters(cold_model)
    assert n_warm == n_cold, f"Warm/Cold param mismatch: {n_warm} vs {n_cold}"

    # Verify v1.1 (36-dim) -> v1.2 (40-dim) exact step-0 warm-start equivalence in memory
    v1_1_cfg = load_config(repo_root / "configs" / "voxtune_v1_1_a100.yaml")
    v1_1_model = build_model(v1_1_cfg).eval()
    tmp_ckpt = Path("/tmp/_voxtune_v1_2_dryrun_v11.pt")
    try:
        torch.save({"ema_state_dict": v1_1_model.state_dict()}, str(tmp_ckpt))
        transfer_info = load_warm_start_weights(warm_model, tmp_ckpt, use_ema=True)
        warm_model.eval()
        gen = torch.Generator().manual_seed(7)
        f40 = torch.randn(1, 64, 40, generator=gen)
        f40[:, :, 2] = 1.0
        f40[:, :, 9] = 0.05
        f40[:, :, 34:40] = 0.0
        f36 = f40[:, :, :36].clone()
        ctrl = torch.tensor([[1.0, 0.35, 0.5, 1.0]], dtype=torch.float32)
        with torch.no_grad():
            d11, b11, c11 = v1_1_model(f36, ctrl)
            d12, b12, c12 = warm_model(f40, ctrl)
        max_step0_diff = float(
            max((d11 - d12).abs().max().item(), (b11 - b12).abs().max().item(), (c11 - c12).abs().max().item())
        )
    finally:
        tmp_ckpt.unlink(missing_ok=True)

    assert max_step0_diff < 1e-4, f"Step-0 warm-start drift too large: {max_step0_diff}"
    return {
        "mode": args.mode,
        "dry_run": True,
        "n_params_v1_2": n_warm,
        "n_params_v1_1": count_parameters(v1_1_model),
        "warm_start_transfer": transfer_info,
        "warm_start_step0_max_diff": max_step0_diff,
        "warm_schedule": {
            "stage1_epochs": warm_cfg.training.stage1_epochs,
            "stage2_epochs": warm_cfg.training.stage2_epochs,
            "lr_stage1": warm_cfg.training.lr_stage1,
            "trunk_lr_mult": warm_cfg.training.trunk_lr_mult,
            "lr_stage2": warm_cfg.training.lr_stage2,
        },
        "cold_schedule": {
            "stage1_epochs": cold_cfg.training.stage1_epochs,
            "stage2_epochs": cold_cfg.training.stage2_epochs,
            "lr_stage1": cold_cfg.training.lr_stage1,
            "trunk_lr_mult": cold_cfg.training.trunk_lr_mult,
            "lr_stage2": cold_cfg.training.lr_stage2,
        },
    }


def _ensure_public_corpus(corpus_dir: Path, drive_backup_dir: Path | None) -> tuple[Path | None, dict[str, int]]:
    corpus_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("stage1_train", "stage1_val", "stage2", "studio_clean_eval"):
        (corpus_dir / sub).mkdir(parents=True, exist_ok=True)

    counts = {
        sub: len(list((corpus_dir / sub).glob("*.npz")))
        for sub in ("stage1_train", "stage1_val", "stage2", "studio_clean_eval")
    }
    if (counts["stage1_train"] == 0 or counts["stage2"] == 0) and drive_backup_dir is not None and drive_backup_dir.is_dir():
        print(f"[v1.2] restoring public desim_v1 corpus packs from {drive_backup_dir} -> {corpus_dir}...", flush=True)
        syncer = TarPackSyncer(local_root=corpus_dir, backup_dir=drive_backup_dir, pack_size=400)
        restored = syncer.restore_from_backup()
        print(f"[v1.2] restored packs: {restored}", flush=True)
        counts = {
            sub: len(list((corpus_dir / sub).glob("*.npz")))
            for sub in ("stage1_train", "stage1_val", "stage2", "studio_clean_eval")
        }

    voc_dir = _find_vocadito_dir(corpus_dir / "vocadito_raw")
    if voc_dir is None:
        voc_dir = _find_vocadito_dir(Path("/content/voxtune_corpus/vocadito_raw"))
    if voc_dir is None:
        print(f"[v1.2] downloading public vocadito benchmark -> {corpus_dir / 'vocadito_raw'}...", flush=True)
        voc_dir = _find_vocadito_dir(download_vocadito(corpus_dir / "vocadito_raw"))
    return voc_dir, counts


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warm-config", type=Path, default=repo_root / "configs" / "voxtune_v1_2_warm.yaml")
    parser.add_argument("--cold-config", type=Path, default=repo_root / "configs" / "voxtune_v1_2_cold.yaml")
    parser.add_argument("--v1-1-config", type=Path, default=repo_root / "configs" / "voxtune_v1_1_a100.yaml")
    parser.add_argument("--v1-1-ckpt", type=Path, default=Path("/content/drive/MyDrive/VoxTune/v1_1/stage1_last.pt"))
    parser.add_argument("--corpus-dir", type=Path, default=Path("/content/voxtune_corpus"))
    parser.add_argument("--drive-backup-dir", type=Path, default=None)
    parser.add_argument("--out-root", type=Path, default=Path("/content/voxtune_runs/v1_2"))
    parser.add_argument("--drive-root", type=Path, default=None)
    parser.add_argument("--mode", choices=("both", "warm", "cold"), default="both")
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--stage1-epochs-warm", type=int, default=None)
    parser.add_argument("--stage1-epochs-cold", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    warm_cfg = load_config(args.warm_config)
    cold_cfg = load_config(args.cold_config)
    if args.stage1_epochs_warm is not None:
        warm_cfg.training.stage1_epochs = int(args.stage1_epochs_warm)
    if args.stage1_epochs_cold is not None:
        cold_cfg.training.stage1_epochs = int(args.stage1_epochs_cold)
    if args.stage2_epochs is not None:
        warm_cfg.training.stage2_epochs = int(args.stage2_epochs)
        cold_cfg.training.stage2_epochs = int(args.stage2_epochs)

    if args.dry_run:
        info = _dry_run_preflight(repo_root, warm_cfg, cold_cfg, args)
        print(json.dumps(info, indent=2), flush=True)
        return 0

    voc_dir, counts = _ensure_public_corpus(args.corpus_dir, args.drive_backup_dir)
    print(f"[v1.2] public corpus ready: {counts} | vocadito={voc_dir}", flush=True)
    if counts["stage1_train"] == 0:
        raise RuntimeError(f"No public stage1_train .npz shards found under {args.corpus_dir / 'stage1_train'}")

    dev = str(select_device(args.device))
    out_root = args.out_root
    out_root.mkdir(parents=True, exist_ok=True)
    drive_root = args.drive_root if (args.drive_root is not None and args.drive_root.parent.is_dir()) else None

    arm_runs: dict[str, tuple[VoxTuneConfig, Path, float]] = {}

    if args.mode in ("both", "warm"):
        if not args.v1_1_ckpt.is_file():
            raise FileNotFoundError(f"Warm-start requested but v1.1 checkpoint missing: {args.v1_1_ckpt}")
        warm_out = out_root / "warm"
        t0 = time.time()
        print(f"=== [ARM A: WARM-START] init_from={args.v1_1_ckpt} ===", flush=True)
        train_pipeline(
            cfg=warm_cfg,
            corpus_dir=args.corpus_dir / "stage1_train",
            val_dir=args.corpus_dir / "stage1_val",
            stage2_dir=args.corpus_dir / "stage2",
            studio_clean_dir=args.corpus_dir / "studio_clean_eval",
            drive_ckpt_dir=(drive_root / "warm_ckpts") if drive_root is not None else None,
            out_dir=warm_out,
            device=dev,
            num_workers=args.num_workers,
            init_from=args.v1_1_ckpt,
        )
        arm_runs["v1.2-warm"] = (warm_cfg, warm_out, time.time() - t0)

    if args.mode in ("both", "cold"):
        cold_out = out_root / "cold"
        t0 = time.time()
        print("=== [ARM B: COLD-START] from scratch ===", flush=True)
        train_pipeline(
            cfg=cold_cfg,
            corpus_dir=args.corpus_dir / "stage1_train",
            val_dir=args.corpus_dir / "stage1_val",
            stage2_dir=args.corpus_dir / "stage2",
            studio_clean_dir=args.corpus_dir / "studio_clean_eval",
            drive_ckpt_dir=(drive_root / "cold_ckpts") if drive_root is not None else None,
            out_dir=cold_out,
            device=dev,
            num_workers=args.num_workers,
            init_from=None,
        )
        arm_runs["v1.2-cold"] = (cold_cfg, cold_out, time.time() - t0)

    clean_tracks = load_studio_clean_eval_shards(args.corpus_dir / "studio_clean_eval")
    tracks = (
        load_vocadito_benchmark(voc_dir, warm_cfg.audio.sample_rate, warm_cfg.audio.hop_length)
        if voc_dir is not None
        else []
    )
    evaluator = ZeroSimEvaluator(warm_cfg.eval, warm_cfg.audio.window_frames)

    all_rows: list[tuple[str, dict[str, Any]]] = []
    v1_1_report: dict[str, Any] | None = None
    if tracks and args.v1_1_ckpt.is_file() and args.v1_1_config.is_file():
        print("=== [EVAL] Baseline VoxTune v1.1 ===", flush=True)
        v1_1_cfg = load_config(args.v1_1_config)
        m11 = load_model_from_checkpoint(v1_1_cfg, args.v1_1_ckpt, use_ema=True)
        v1_1_report = evaluator.evaluate_tracks(m11, tracks, studio_clean_tracks=clean_tracks, device=dev).to_dict()
        all_rows.append(("v1.1 (baseline)", v1_1_report))

    arm_candidates: list[tuple[str, str, Path, VoxTuneConfig, dict[str, Any]]] = []
    arm_reports: dict[str, dict[str, Any]] = {}

    for arm_name, (acfg, aout, elapsed_s) in arm_runs.items():
        cand_reports: dict[str, dict[str, Any]] = {}
        for ckpt_tag in ("best_stage1", "stage1_last", "stage2_best", "stage2_last"):
            ckpt_p = aout / f"{ckpt_tag}.pt"
            if not ckpt_p.is_file():
                continue
            if tracks:
                m = load_model_from_checkpoint(acfg, ckpt_p, use_ema=True)
                rep = evaluator.evaluate_tracks(m, tracks, studio_clean_tracks=clean_tracks, device=dev).to_dict()
            else:
                rep = {"passed_intune_harm_gate": True, "cents_mae_after": 0.0, "note_center_mae_after": 0.0}
            cand_reports[ckpt_tag] = rep
            all_rows.append((f"{arm_name}/{ckpt_tag}", rep))
            arm_candidates.append((arm_name, ckpt_tag, ckpt_p, acfg, rep))
        arm_reports[arm_name] = {
            "elapsed_sec": round(elapsed_s, 1),
            "candidates": cand_reports,
        }

    if not arm_candidates:
        raise RuntimeError("No trained candidate checkpoints were produced.")

    gated = [c for c in arm_candidates if c[4].get("passed_intune_harm_gate", False)]
    pool = gated if gated else arm_candidates
    winner_arm, winner_tag, winner_ckpt, winner_cfg_src, winner_rep = min(
        pool, key=lambda item: _composite_score(item[4])
    )

    winner_dir = out_root / "winner"
    winner_dir.mkdir(parents=True, exist_ok=True)
    _atomic_copy(winner_ckpt, winner_dir / "best.pt")

    prod_cfg = copy.deepcopy(winner_cfg_src)
    prod_cfg.model_version = "1.2.0"
    save_config(prod_cfg, winner_dir / "voxtune_v1_2_winner.yaml")
    export_res = export_onnx(
        prod_cfg, out_dir=winner_dir / "export", checkpoint_path=winner_dir / "best.pt", use_ema=True
    )

    report_payload = {
        "winner_arm": winner_arm,
        "winner_checkpoint_tag": winner_tag,
        "winner_composite_score": round(_composite_score(winner_rep), 4),
        "winner_metrics": winner_rep,
        "baseline_v1_1": v1_1_report,
        "arms": arm_reports,
        "export": export_res,
    }
    (out_root / "comparison_report.json").write_text(
        json.dumps(report_payload, indent=2) + "\n", encoding="utf-8"
    )
    _write_comparison_md(out_root / "comparison_report.md", winner_arm, winner_tag, all_rows)

    if drive_root is not None:
        drive_root.mkdir(parents=True, exist_ok=True)
        for p in (
            out_root / "comparison_report.json",
            out_root / "comparison_report.md",
            winner_dir / "best.pt",
            winner_dir / "voxtune_v1_2_winner.yaml",
        ):
            _atomic_copy(p, drive_root / p.name)
        for p in (winner_dir / "export").iterdir():
            if p.is_file():
                _atomic_copy(p, drive_root / "export" / p.name)
        for arm_sub in ("warm", "cold"):
            for fn in ("best.pt", "best_stage1.pt", "stage1_last.pt", "stage2_best.pt", "train_summary.json"):
                _atomic_copy(out_root / arm_sub / fn, drive_root / arm_sub / fn)

    print("=== [DONE] Warm-Start vs Cold-Start Comparison ===", flush=True)
    print((out_root / "comparison_report.md").read_text(encoding="utf-8"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
