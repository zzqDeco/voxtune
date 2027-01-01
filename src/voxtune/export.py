"""Export VoxTuneNet to static ONNX (opset 17) + voxtune_config.json + parity check."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch

from voxtune.config import VoxTuneConfig
from voxtune.model import build_model


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def load_model_from_checkpoint(
    cfg: VoxTuneConfig, checkpoint_path: str | Path | None = None, use_ema: bool = True
) -> torch.nn.Module:
    model = build_model(cfg)
    if checkpoint_path is not None:
        try:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)
        except Exception:
            ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
        key = "ema_state_dict" if (use_ema and "ema_state_dict" in ckpt) else "model_state_dict"
        state = ckpt[key] if isinstance(ckpt, dict) and key in ckpt else ckpt
        model.load_state_dict(state)
    model.eval()
    return model


def export_onnx(
    cfg: VoxTuneConfig,
    out_dir: str | Path,
    checkpoint_path: str | Path | None = None,
    use_ema: bool = True,
    opset_version: int | None = None,
    parity_atol: float | None = None,
) -> dict[str, Any]:
    """Export `VoxTuneNet` to static ONNX (`opset 17`), runtime JSON, and verify parity."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    onnx_path = out / "voxtune.onnx"
    model_onnx_path = out / "model.onnx"
    cfg_path = out / "voxtune_config.json"
    manifest_path = out / "export_manifest.json"

    opset = int(cfg.export.opset_version if opset_version is None else opset_version)
    atol = float(cfg.export.parity_atol if parity_atol is None else parity_atol)
    t_win = int(cfg.export.static_window_frames)

    model = load_model_from_checkpoint(cfg, checkpoint_path, use_ema=use_ema)

    gen = torch.Generator().manual_seed(0)
    feats = torch.randn(1, t_win, cfg.features.dim, generator=gen, dtype=torch.float32)
    # Set realistic mask/probability channels [2]=voiced_mask, [9]=sibilant_prob, and [34..40] for v1.2
    feats[:, :, 2] = (torch.rand(1, t_win, generator=gen) > 0.2).to(torch.float32)
    feats[:, :, 9] = torch.rand(1, t_win, generator=gen) * 0.4
    if cfg.features.dim >= 40:
        feats[:, :, 34] = (torch.rand(1, t_win, generator=gen) * 2.0 - 1.0) * 0.4
        feats[:, :, 35] = torch.rand(1, t_win, generator=gen) * 0.9
        feats[:, :, 36] = torch.rand(1, t_win, generator=gen) * 2.0 - 1.0
        feats[:, :, 37] = torch.rand(1, t_win, generator=gen) * 0.5
        feats[:, :, 38] = (torch.rand(1, t_win, generator=gen) * 2.0 - 1.0) * 0.5
        feats[:, :, 39] = torch.rand(1, t_win, generator=gen)
    ctrls = torch.tensor([[0.85, 0.7, 0.5, 0.65]], dtype=torch.float32)

    with torch.no_grad():
        pt_delta, pt_bnd, pt_ctr = model(feats, ctrls)

    export_kwargs: dict[str, Any] = {
        "input_names": ["features", "controls"],
        "output_names": ["delta_cents", "note_boundary_probs", "note_center_delta_cents"],
        "opset_version": opset,
        "do_constant_folding": True,
    }
    try:
        torch.onnx.export(model, (feats, ctrls), str(model_onnx_path), dynamo=False, **export_kwargs)
    except TypeError:
        torch.onnx.export(model, (feats, ctrls), str(model_onnx_path), **export_kwargs)

    # Keep both Android pack convention (`model.onnx`) and historical `voxtune.onnx`
    shutil.copy2(model_onnx_path, onnx_path)
    cfg_path.write_text(cfg.to_runtime_json(indent=2), encoding="utf-8")

    # Numerical parity verification via ONNXRuntime
    sess = ort.InferenceSession(str(model_onnx_path), providers=["CPUExecutionProvider"])
    ort_outs = sess.run(
        None,
        {
            "features": feats.numpy(),
            "controls": ctrls.numpy(),
        },
    )
    diff_delta = float(np.max(np.abs(pt_delta.numpy() - ort_outs[0])))
    diff_bnd = float(np.max(np.abs(pt_bnd.numpy() - ort_outs[1])))
    diff_ctr = float(np.max(np.abs(pt_ctr.numpy() - ort_outs[2])))
    max_diff = max(diff_delta, diff_bnd, diff_ctr)

    bnd_atol = min(atol, 1.0e-4)
    if max(diff_delta, diff_ctr) > atol or diff_bnd > bnd_atol:
        raise RuntimeError(
            f"ONNX parity check failed: cents_diff={max(diff_delta, diff_ctr):.3e} (atol={atol:.3e}), "
            f"bnd_diff={diff_bnd:.3e} (atol={bnd_atol:.3e})"
        )

    sha256 = _sha256_file(model_onnx_path)
    size_bytes = model_onnx_path.stat().st_size
    manifest = {
        "packId": cfg.pack_id,
        "version": cfg.model_version,
        "artifact": "model.onnx",
        "sha256": sha256,
        "sizeBytes": size_bytes,
        "opsetVersion": opset,
        "maxAbsDiff": max_diff,
        "diffDeltaCents": diff_delta,
        "diffNoteBoundaryProbs": diff_bnd,
        "diffNoteCenterDeltaCents": diff_ctr,
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    return {
        "onnx_path": str(onnx_path),
        "model_onnx_path": str(model_onnx_path),
        "config_path": str(cfg_path),
        "manifest_path": str(manifest_path),
        "sha256": sha256,
        "size_bytes": size_bytes,
        "opset_version": opset,
        "max_abs_diff": max_diff,
        "diff_delta_cents": diff_delta,
        "diff_note_boundary_probs": diff_bnd,
        "diff_note_center_delta_cents": diff_ctr,
    }
