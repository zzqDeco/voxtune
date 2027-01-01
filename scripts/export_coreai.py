#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export VoxTuneNet to standalone Apple 27 CoreAI (`.aimodel`) pack + manifest."""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch

from voxtune.config import load_config
from voxtune.export import load_model_from_checkpoint


def canonical_sha256_and_size(path: Path) -> tuple[str, int]:
    """Compute canonical SHA-256 and byte size matching Apple model pack managers."""
    digest = hashlib.sha256()
    if path.is_file():
        size = 0
        with path.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
                size += len(chunk)
        return digest.hexdigest(), size

    if not path.is_dir():
        raise FileNotFoundError(f"Expected file or directory at {path}")

    entries: list[tuple[str, Path]] = []
    for child in path.rglob("*"):
        if not child.is_file() or child.name == ".DS_Store":
            continue
        entries.append((child.relative_to(path).as_posix(), child))
    entries.sort(key=lambda item: item[0].encode("utf-8"))

    total_size = 0
    for rel, child in entries:
        file_size = child.stat().st_size
        total_size += file_size
        digest.update(rel.encode("utf-8"))
        digest.update(b"\x00")
        digest.update(f"{file_size}\n".encode("utf-8"))
        with child.open("rb") as handle:
            while chunk := handle.read(1024 * 1024):
                digest.update(chunk)
    return digest.hexdigest(), total_size


class _FP16CoreWrapper(torch.nn.Module):
    """Runs VoxTuneNet backbone in FP16 while preserving FP32 external tensor contract."""

    def __init__(self, inner: torch.nn.Module) -> None:
        super().__init__()
        self.inner = inner.half()

    def forward(
        self, features: torch.Tensor, controls: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        d, b, c = self.inner(features.to(torch.float16), controls.to(torch.float16))
        return d.to(torch.float32), b.to(torch.float32), c.to(torch.float32)


def verify_fp16_parity(
    fp32_model: torch.nn.Module,
    fp16_model: torch.nn.Module,
    window_frames: int,
    feat_dim: int,
    controls_dim: int,
) -> dict[str, float]:
    gen = torch.Generator().manual_seed(2026)
    feats = torch.randn(1, window_frames, feat_dim, generator=gen, dtype=torch.float32)
    feats[:, :, 2] = (torch.rand(1, window_frames, generator=gen) > 0.2).to(torch.float32)
    feats[:, :, 9] = torch.rand(1, window_frames, generator=gen) * 0.4
    if feat_dim >= 40:
        feats[:, :, 34] = (torch.rand(1, window_frames, generator=gen) * 2.0 - 1.0) * 0.4
        feats[:, :, 35] = torch.rand(1, window_frames, generator=gen) * 0.9
        feats[:, :, 36] = torch.rand(1, window_frames, generator=gen) * 2.0 - 1.0
        feats[:, :, 37] = torch.rand(1, window_frames, generator=gen) * 0.5
        feats[:, :, 38] = (torch.rand(1, window_frames, generator=gen) * 2.0 - 1.0) * 0.5
        feats[:, :, 39] = torch.rand(1, window_frames, generator=gen)
    ctrls = torch.tensor([[1.0, 0.35, 0.5, 1.0]], dtype=torch.float32)[:, :controls_dim]

    with torch.no_grad():
        d32, b32, c32 = fp32_model(feats, ctrls)
        d16, b16, c16 = fp16_model(feats, ctrls)

    dd = (d32 - d16).abs().numpy()
    dc = (c32 - c16).abs().numpy()
    db = (b32 - b16).abs().numpy()
    metrics = {
        "median_cents_diff": float(np.median(dd)),
        "max_cents_diff": float(np.max(dd)),
        "max_center_cents_diff": float(np.max(dc)),
        "max_boundary_diff": float(np.max(db)),
    }
    if metrics["median_cents_diff"] >= 0.25 or metrics["max_cents_diff"] >= 2.0:
        raise RuntimeError(f"VoxTune FP16 parity gate failed: {metrics}")
    return metrics


def export_coreai_pack(
    config_path: Path,
    out_dir: Path,
    checkpoint_path: Path | None = None,
    precision: str = "fp16",
    use_ema: bool = True,
) -> dict[str, Any]:
    from coreai_torch import TorchConverter, get_decomp_table

    cfg = load_config(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    aimodel_path = out_dir / "model.aimodel"
    cfg_out_path = out_dir / "voxtune_config.json"
    manifest_path = out_dir / "model-manifest.json"

    fp32_model = load_model_from_checkpoint(cfg, checkpoint_path, use_ema=use_ema).eval()
    t_win = int(cfg.export.static_window_frames)
    f_dim = int(cfg.features.dim)
    c_dim = int(cfg.features.controls_dim)

    if precision == "fp16":
        model_to_export: torch.nn.Module = _FP16CoreWrapper(copy.deepcopy(fp32_model)).eval()
        parity = verify_fp16_parity(fp32_model, model_to_export, t_win, f_dim, c_dim)
    elif precision == "fp32":
        model_to_export = fp32_model
        parity = {
            "median_cents_diff": 0.0,
            "max_cents_diff": 0.0,
            "max_center_cents_diff": 0.0,
            "max_boundary_diff": 0.0,
        }
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    example_feats = torch.zeros((1, t_win, f_dim), dtype=torch.float32)
    example_ctrls = torch.tensor([[1.0, 0.35, 0.5, 1.0]], dtype=torch.float32)[:, :c_dim]

    print(f"[coreai] tracing VoxTuneNet ({precision}, [1, {t_win}, {f_dim}] + [1, {c_dim}])...", flush=True)
    exported = torch.export.export(
        model_to_export, (example_feats, example_ctrls)
    ).run_decompositions(get_decomp_table())

    converter = TorchConverter()
    converter.add_exported_program(
        exported,
        input_names=["features", "controls"],
        output_names=["delta_cents", "note_boundary_probs", "note_center_delta_cents"],
        entrypoint_name="main",
    )
    program = converter.to_coreai()

    if aimodel_path.exists():
        if aimodel_path.is_dir():
            shutil.rmtree(aimodel_path)
        else:
            aimodel_path.unlink()
    program.save_asset(aimodel_path.resolve())

    cfg_out_path.write_text(cfg.to_runtime_json(indent=2) + "\n", encoding="utf-8")
    sha256, size_bytes = canonical_sha256_and_size(aimodel_path)

    manifest = {
        "schemaVersion": 1,
        "packId": cfg.pack_id,
        "version": cfg.model_version,
        "format": "coreai-aimodel",
        "precision": precision,
        "entrypoint": "main",
        "artifact": "model.aimodel",
        "sha256": sha256,
        "sizeBytes": size_bytes,
        "nonCommercialOnly": True,
        "weightsLicense": "CC-BY-NC-SA-4.0",
        "codeLicense": "Apache-2.0",
        "generatedAt": dt.datetime.now(dt.timezone.utc).isoformat(),
        "parity": parity,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/voxtune_v1_a100.yaml"))
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--precision", choices=("fp16", "fp32"), default="fp16")
    parser.add_argument("--no-ema", action="store_true")
    args = parser.parse_args()

    manifest = export_coreai_pack(
        config_path=args.config,
        out_dir=args.out_dir,
        checkpoint_path=args.checkpoint,
        precision=args.precision,
        use_ema=not bool(args.no_ema),
    )
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
