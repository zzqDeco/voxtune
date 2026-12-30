#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end Colab A100 orchestrator for VoxTune v1 corpus build, training, eval, and export."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path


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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-dir", type=Path, default=Path("/content/voxtune"))
    parser.add_argument("--config", type=str, default="configs/voxtune_v1_a100.yaml")
    parser.add_argument("--corpus-dir", type=Path, default=Path("/content/voxtune_corpus"))
    parser.add_argument("--run-dir", type=Path, default=Path("/content/voxtune_runs/v1"))
    parser.add_argument("--drive-root", type=Path, default=Path("/content/drive/MyDrive/VoxTune/v1"))
    parser.add_argument("--multitrack-pt-dir", action="append", default=["/content/corpus_v3/shards"])
    parser.add_argument("--multitrack-val-pt", type=str, default="/content/corpus_v3/val_gold_musdb18hq.pt")
    parser.add_argument("--exclude-uid-prefix", action="append", default=["gtsinger/"])
    parser.add_argument("--max-gtsinger-utterances", type=int, default=1600)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--force-rebuild-corpus", action="store_true")
    parser.add_argument("--done-flag", type=Path, default=Path("/content/ALL_DONE_VOXTUNE_V1"))
    args = parser.parse_args()

    repo = args.repo_dir.resolve()
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{repo / 'src'}:{env.get('PYTHONPATH', '')}".rstrip(":")
    env["PYTHONUNBUFFERED"] = "1"

    drive_available = args.drive_root.parent.parent.is_dir()
    drive_packs = args.drive_root / "corpus_packs" if drive_available else None
    drive_ckpts = args.drive_root / "checkpoints" if drive_available else None

    print(
        f"[voxtune-pipeline] starting corpus build -> train -> eval -> export "
        f"(drive_available={drive_available})",
        flush=True,
    )

    # Reuse cached vocadito benchmark audio/annotations if already extracted on host
    cached_voc = Path("/content/voxtune_corpus/vocadito_raw")
    dst_voc = args.corpus_dir / "vocadito_raw"
    if _find_vocadito_dir(dst_voc) is None and _find_vocadito_dir(cached_voc) is not None:
        args.corpus_dir.mkdir(parents=True, exist_ok=True)
        try:
            if not dst_voc.exists():
                dst_voc.symlink_to(cached_voc)
            print(f"[voxtune-pipeline] reused cached vocadito -> {dst_voc}", flush=True)
        except OSError:
            shutil.copytree(cached_voc, dst_voc, dirs_exist_ok=True)
            print(f"[voxtune-pipeline] copied cached vocadito -> {dst_voc}", flush=True)

    build_cmd = [
        sys.executable,
        "-u",
        str(repo / "scripts" / "build_desim_corpus.py"),
        "--output",
        str(args.corpus_dir),
        "--download-vocadito",
        "--stream-gtsinger",
        "--max-gtsinger-utterances",
        str(args.max_gtsinger_utterances),
        "--use-fcpe",
        "--disallow-synthetic-fallback",
    ]
    for mt_dir in args.multitrack_pt_dir:
        build_cmd.extend(["--multitrack-pt-dir", str(mt_dir)])
    if args.multitrack_val_pt:
        build_cmd.extend(["--multitrack-val-pt", str(args.multitrack_val_pt)])
    for pfx in args.exclude_uid_prefix:
        build_cmd.extend(["--exclude-uid-prefix", str(pfx)])
    if drive_packs is not None:
        build_cmd.extend(["--drive-backup-dir", str(drive_packs)])

    corpus_ready = (
        not args.force_rebuild_corpus
        and (args.corpus_dir / "manifest.json").is_file()
        and _find_vocadito_dir(args.corpus_dir / "vocadito_raw") is not None
        and (args.corpus_dir / "stage1_train").is_dir()
        and any((args.corpus_dir / "stage1_train").glob("*.npz"))
        and (args.corpus_dir / "stage2").is_dir()
        and any((args.corpus_dir / "stage2").glob("*.npz"))
    )
    if corpus_ready:
        print(
            f"[voxtune-pipeline] step 1/2: corpus already built at {args.corpus_dir}, skipping rebuild.",
            flush=True,
        )
    else:
        print(f"[voxtune-pipeline] step 1/2: {' '.join(build_cmd)}", flush=True)
        subprocess.check_call(build_cmd, cwd=str(repo), env=env)

    voc_dir = _find_vocadito_dir(args.corpus_dir / "vocadito_raw")
    train_cmd = [
        sys.executable,
        "-u",
        str(repo / "scripts" / "colab_train_v1.py"),
        "--config",
        str(repo / args.config),
        "--corpus",
        str(args.corpus_dir / "stage1_train"),
        "--val-corpus",
        str(args.corpus_dir / "stage1_val"),
        "--stage2-corpus",
        str(args.corpus_dir / "stage2"),
        "--studio-clean-eval",
        str(args.corpus_dir / "studio_clean_eval"),
        "--out",
        str(args.run_dir),
        "--num-workers",
        str(args.num_workers),
    ]
    if voc_dir is not None:
        train_cmd.extend(["--vocadito", str(voc_dir)])
    if drive_ckpts is not None:
        train_cmd.extend(["--drive-ckpt-dir", str(drive_ckpts)])

    print(f"[voxtune-pipeline] step 2/2: {' '.join(train_cmd)}", flush=True)
    subprocess.check_call(train_cmd, cwd=str(repo), env=env)

    if drive_available:
        print(f"[voxtune-pipeline] copying final artifacts to {args.drive_root}...", flush=True)
        for fname in (
            "best.pt",
            "best_stage1.pt",
            "stage1_last.pt",
            "stage2_best.pt",
            "train_summary.json",
            "zero_sim_report.json",
            "zero_sim_report.md",
        ):
            _atomic_copy(args.run_dir / fname, args.drive_root / fname)
        exp_dir = args.run_dir / "export"
        if exp_dir.is_dir():
            for item in exp_dir.iterdir():
                if item.is_file():
                    _atomic_copy(item, args.drive_root / "export" / item.name)
        _atomic_copy(args.corpus_dir / "manifest.json", args.drive_root / "corpus_manifest.json")

    args.done_flag.parent.mkdir(parents=True, exist_ok=True)
    args.done_flag.write_text(f"done_at={time.time():.0f}\n", encoding="utf-8")
    print(f"[voxtune-pipeline] ALL_DONE flag written -> {args.done_flag}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
