"""2-stage VoxTune trainer (Stage 1 supervised + Stage 2 unpaired real + replay) with harm gate."""

from __future__ import annotations

import copy
import json
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from voxtune.config import VoxTuneConfig
from voxtune.dataset import (
    PublicStemResidualPool,
    Stage2UnpairedRealDataset,
    VoxTuneShardDataset,
    load_studio_clean_eval_shards,
)
from voxtune.features import extract_features_100hz
from voxtune.losses import Stage1Loss, Stage2UnpairedLoss
from voxtune.model import VoxTuneNet, build_model, count_parameters


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """FP32 exponential moving average wrapper for stable checkpointing & export."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.decay = float(decay)
        self.shadow = copy.deepcopy(model).to(torch.float32)
        self.shadow.eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        for s_p, m_p in zip(self.shadow.parameters(), model.parameters()):
            s_p.data.mul_(self.decay).add_(m_p.detach().to(torch.float32), alpha=1.0 - self.decay)
        for s_b, m_b in zip(self.shadow.buffers(), model.buffers()):
            s_b.data.copy_(m_b.detach())


def select_device(preferred: str | None = None) -> torch.device:
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _atomic_copy_file(src: Path, dst: Path) -> None:
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        tmp.replace(dst)
    except OSError as exc:
        print(f"[train] WARNING: failed mirroring {src.name} -> {dst}: {exc}", flush=True)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: ModelEMA,
    cfg: VoxTuneConfig,
    stage: int,
    epoch: int,
    val_loss: float,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: Any = None,
    extra: dict[str, Any] | None = None,
    drive_ckpt_dir: Path | None = None,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    payload: dict[str, Any] = {
        "stage": int(stage),
        "epoch": int(epoch),
        "val_loss": float(val_loss),
        "model_state_dict": model.state_dict(),
        "ema_state_dict": ema.shadow.state_dict(),
        "config": cfg.to_dict(),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if extra:
        payload.update(extra)
    torch.save(payload, str(tmp))
    tmp.replace(p)
    if drive_ckpt_dir is not None:
        _atomic_copy_file(p, drive_ckpt_dir / p.name)


def load_warm_start_weights(
    model: VoxTuneNet,
    ckpt_path: str | Path,
    *,
    use_ema: bool = True,
) -> dict[str, Any]:
    """Transfer weights from a v1.1 (36-dim) or v1.2 (40-dim) checkpoint into `model`.

    When transferring from a 36-dim v1.1 checkpoint into a 40-dim `causal_ref_adapter=True`
    v1.2 model, `input_proj.weight` (`[d_model, 40]`) is sliced cleanly along columns
    `[0..33, 36..39]` into `[d_model, 38]` (34 base features + 4 controls), all ConvNeXt,
    RoPE MHA, and factorized head weights transfer 1-to-1, and `ref_adapter` remains at
    zero-output initialization so step-0 predictions match v1.1 no-ref mode bit-for-bit.
    """
    payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(payload, dict):
        key = "ema_state_dict" if (use_ema and "ema_state_dict" in payload) else "model_state_dict"
        src_state = payload[key] if key in payload else payload
    else:
        src_state = payload

    dst_state = model.state_dict()
    copied: list[str] = []
    sliced: list[str] = []
    skipped: list[str] = []

    for name, dst_t in dst_state.items():
        if name not in src_state:
            skipped.append(name)
            continue
        src_t = src_state[name]
        if src_t.shape == dst_t.shape:
            dst_state[name] = src_t.to(dtype=dst_t.dtype, device=dst_t.device).clone()
            copied.append(name)
        elif (
            name == "input_proj.weight"
            and model.causal_ref_adapter
            and src_t.ndim == 2
            and dst_t.ndim == 2
            and src_t.shape[0] == dst_t.shape[0]
            and src_t.shape[1] == 36 + model.controls_dim
            and dst_t.shape[1] == 34 + model.controls_dim
        ):
            keep_cols = list(range(34)) + list(range(36, 36 + model.controls_dim))
            dst_state[name] = src_t[:, keep_cols].to(dtype=dst_t.dtype, device=dst_t.device).clone()
            sliced.append(name)
        else:
            skipped.append(name)

    model.load_state_dict(dst_state, strict=True)
    return {
        "checkpoint": str(ckpt_path),
        "copied_tensors": len(copied),
        "sliced_tensors": sliced,
        "fresh_init_tensors": len(skipped),
    }


def _build_stage1_optimizer(model: VoxTuneNet, cfg: VoxTuneConfig) -> torch.optim.Optimizer:
    base_lr = float(cfg.training.lr_stage1)
    trunk_mult = float(cfg.training.trunk_lr_mult)
    if not getattr(model, "causal_ref_adapter", False) or abs(trunk_mult - 1.0) < 1e-6:
        return torch.optim.AdamW(
            model.parameters(), lr=base_lr, weight_decay=cfg.training.weight_decay
        )

    fast_params: list[torch.nn.Parameter] = []
    trunk_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("ref_adapter.", "center_head.", "pitch_head.", "glide_gate_head.")):
            fast_params.append(p)
        else:
            trunk_params.append(p)

    groups: list[dict[str, Any]] = []
    if trunk_params:
        groups.append({"params": trunk_params, "lr": base_lr * trunk_mult})
    if fast_params:
        groups.append({"params": fast_params, "lr": base_lr})
    return torch.optim.AdamW(groups, lr=base_lr, weight_decay=cfg.training.weight_decay)


@torch.no_grad()
def _evaluate_ema(
    ema_model: nn.Module,
    dl_val: DataLoader,
    s1_loss_fn: Stage1Loss,
    studio_clean_tracks: list[dict[str, Any]],
    cfg: VoxTuneConfig,
    dev: torch.device,
) -> dict[str, Any]:
    ema_model.eval()
    val_losses: list[float] = []
    abs_errs: list[torch.Tensor] = []

    for batch in dl_val:
        feats = batch["features"].to(dev)
        ctrls = batch["controls"].to(dev)
        dtgt = batch["delta_target_cents"].to(dev)
        btgt = batch["note_boundaries"].to(dev)
        ctgt = batch["note_center_delta_cents"].to(dev)
        vm = batch["voiced_mask"].to(dev)

        if hasattr(ema_model, "forward_with_logits"):
            d_pred, b_logits, c_pred = ema_model.forward_with_logits(feats, ctrls)
            _, metrics = s1_loss_fn(
                d_pred, torch.sigmoid(b_logits), c_pred, dtgt, btgt, ctgt, vm, boundary_logits=b_logits
            )
        else:
            d_pred, b_pred, c_pred = ema_model(feats, ctrls)
            _, metrics = s1_loss_fn(d_pred, b_pred, c_pred, dtgt, btgt, ctgt, vm)
        val_losses.append(metrics["total"])
        mask = vm > 0.5
        if bool(mask.any()):
            abs_errs.append((d_pred[mask] - dtgt[mask]).abs().detach().cpu())

    val_loss = float(np.mean(val_losses)) if val_losses else float("inf")
    val_mae = float(torch.cat(abs_errs).mean().item()) if abs_errs else 0.0

    # Studio In-Tune Zero-Harm check (< 4.0 cents median absolute delta)
    harm_vals: list[float] = []
    win_t = int(cfg.audio.window_frames)
    ctrl_eval = torch.tensor([[1.0, 0.35, 0.5, 1.0]], dtype=torch.float32, device=dev)
    for tr in studio_clean_tracks:
        feats_t = extract_features_100hz(
            tr["f0_hz"],
            tr["conf"],
            tr.get("bgm_chroma"),
            tr.get("log_rms_norm"),
            tr.get("sibilant_prob"),
            feature_dim=cfg.features.dim,
        )
        t_len = feats_t.shape[0]
        if t_len > win_t:
            feats_t = feats_t[:win_t]
        vm_np = feats_t[:, 2].numpy() > 0.5
        if not np.any(vm_np):
            continue
        d_c, _, _ = ema_model(feats_t.unsqueeze(0).to(dev), ctrl_eval)
        d_np = d_c.squeeze(0).detach().cpu().numpy()
        harm_vals.extend(np.abs(d_np[vm_np]).tolist())

    harm_med = float(np.median(harm_vals)) if harm_vals else 0.0
    passed_gate = harm_med < float(cfg.eval.intune_harm_gate_cents)
    return {
        "val_loss": val_loss,
        "val_mae_cents": val_mae,
        "intune_harm_median_cents": harm_med,
        "passed_harm_gate": passed_gate,
    }


def _next_batch(it_holder: list[Any], dl: DataLoader) -> dict[str, torch.Tensor]:
    try:
        return next(it_holder[0])
    except StopIteration:
        it_holder[0] = iter(dl)
        return next(it_holder[0])


def train_pipeline(
    cfg: VoxTuneConfig,
    corpus_dir: str | Path,
    out_dir: str | Path,
    stage2_dir: str | Path | None = None,
    val_dir: str | Path | None = None,
    studio_clean_dir: str | Path | None = None,
    drive_ckpt_dir: str | Path | None = None,
    device: str | None = None,
    stage1_epochs: int | None = None,
    stage2_epochs: int | None = None,
    num_workers: int = 0,
    resume: bool = True,
    init_from: str | Path | None = None,
) -> dict[str, Any]:
    """Run Stage 1 supervised training followed by harm-gated Stage 2 replay fine-tuning."""
    seed_everything(cfg.training.seed)
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    drive_dir = Path(drive_ckpt_dir) if drive_ckpt_dir is not None else None
    if drive_dir is not None:
        drive_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(dev)
    warm_start_info: dict[str, Any] | None = None
    init_ckpt_str = str(init_from) if init_from is not None else cfg.training.init_from_checkpoint
    latest_ckpt = out / "latest.pt"
    if not latest_ckpt.is_file() and drive_dir is not None and (drive_dir / "latest.pt").is_file():
        _atomic_copy_file(drive_dir / "latest.pt", latest_ckpt)
    if init_ckpt_str and not (resume and latest_ckpt.is_file()):
        warm_start_info = load_warm_start_weights(model, init_ckpt_str, use_ema=True)
        model = model.to(dev)
        print(
            f"[train] warm-started from {warm_start_info['checkpoint']} "
            f"(copied={warm_start_info['copied_tensors']}, sliced={warm_start_info['sliced_tensors']}, "
            f"fresh={warm_start_info['fresh_init_tensors']})",
            flush=True,
        )

    ema = ModelEMA(model, decay=cfg.training.ema_decay)
    n_params = count_parameters(model)

    use_amp = bool(cfg.training.amp and dev.type == "cuda")
    amp_dtype = (
        torch.bfloat16
        if (dev.type == "cuda" and torch.cuda.is_bf16_supported())
        else torch.float16
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    pool_dirs: list[str | Path] = []
    if stage2_dir is not None and Path(stage2_dir).is_dir() and any(Path(stage2_dir).glob("*.npz")):
        pool_dirs.append(stage2_dir)
    else:
        pool_dirs.append(corpus_dir)
    residual_pool = PublicStemResidualPool(pool_dirs)

    ds_train = VoxTuneShardDataset(
        corpus_dir=corpus_dir,
        window_frames=cfg.audio.window_frames,
        identity_ratio=cfg.training.identity_ratio,
        ref_dropout_prob=cfg.features.ref_dropout_prob,
        guide_ref_aug_prob=cfg.training.guide_ref_aug_prob,
        is_train=True,
        seed=cfg.training.seed,
        feature_dim=cfg.features.dim,
        deoracle_ref_prob=cfg.training.deoracle_ref_prob,
        residual_pool=residual_pool,
    )
    if len(ds_train) == 0:
        raise ValueError(f"No .npz shards found in {corpus_dir}")

    pin = dev.type == "cuda"
    dl_train = DataLoader(
        ds_train,
        batch_size=min(cfg.training.batch_size, len(ds_train)),
        shuffle=True,
        drop_last=False,
        num_workers=max(0, int(num_workers)),
        pin_memory=pin,
    )

    val_src = Path(val_dir) if (val_dir is not None and Path(val_dir).is_dir() and any(Path(val_dir).glob("*.npz"))) else Path(corpus_dir)
    ds_val = VoxTuneShardDataset(
        corpus_dir=val_src,
        window_frames=cfg.audio.window_frames,
        identity_ratio=0.0,
        ref_dropout_prob=0.0,
        transpose_range_st=0,
        is_train=False,
        seed=cfg.training.seed + 999,
        feature_dim=cfg.features.dim,
    )
    dl_val = DataLoader(
        ds_val,
        batch_size=min(cfg.training.batch_size, len(ds_val)),
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=pin,
    )

    studio_clean_tracks = (
        load_studio_clean_eval_shards(studio_clean_dir) if studio_clean_dir is not None else []
    )

    s1_epochs = cfg.training.stage1_epochs if stage1_epochs is None else int(stage1_epochs)
    s2_epochs = cfg.training.stage2_epochs if stage2_epochs is None else int(stage2_epochs)
    s1_loss_fn = Stage1Loss(cfg.training.stage1_loss)
    s2_loss_fn = Stage2UnpairedLoss(cfg.training.stage2_loss)

    history: list[dict[str, Any]] = []
    best_s1_val_loss = float("inf")
    best_s1_gated_epoch = 0
    best_s2_val_loss = float("inf")
    resume_stage = 1
    resume_epoch = 0

    for aux_name in ("best.pt", "best_stage1.pt", "stage1_last.pt", "stage2_best.pt"):
        if not (out / aux_name).is_file() and drive_dir is not None and (drive_dir / aux_name).is_file():
            _atomic_copy_file(drive_dir / aux_name, out / aux_name)

    resume_state: dict[str, Any] | None = None
    if resume and latest_ckpt.is_file():
        try:
            resume_state = torch.load(str(latest_ckpt), map_location=dev, weights_only=False)
            model.load_state_dict(resume_state["model_state_dict"])
            ema.shadow.load_state_dict(resume_state["ema_state_dict"])
            resume_stage = int(resume_state.get("stage", 1))
            resume_epoch = int(resume_state.get("epoch", 0))
            best_s1_val_loss = float(resume_state.get("best_s1_val_loss", float("inf")))
            best_s1_gated_epoch = int(resume_state.get("best_s1_gated_epoch", 0))
            best_s2_val_loss = float(resume_state.get("best_s2_val_loss", float("inf")))
            history = list(resume_state.get("history", []))
            print(
                f"[train] resumed from latest.pt stage={resume_stage} epoch={resume_epoch} "
                f"best_s1={best_s1_val_loss:.4f}",
                flush=True,
            )
        except Exception as exc:
            print(f"[train] WARNING: could not resume from latest.pt ({exc}); starting fresh.", flush=True)
            resume_state = None
            resume_stage = 1
            resume_epoch = 0

    # Stage 1: Supervised De-Sim training
    if s1_epochs > 0 and (resume_stage == 1 and resume_epoch < s1_epochs):
        opt = _build_stage1_optimizer(model, cfg)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=max(1, s1_epochs), eta_min=cfg.training.lr_stage1 * 0.06
        )
        start_ep = 1
        if resume_state is not None and resume_stage == 1:
            if "optimizer_state_dict" in resume_state:
                opt.load_state_dict(resume_state["optimizer_state_dict"])
            if "scheduler_state_dict" in resume_state:
                sched.load_state_dict(resume_state["scheduler_state_dict"])
            start_ep = resume_epoch + 1

        for epoch in range(start_ep, s1_epochs + 1):
            model.train()
            totals = []
            for batch in dl_train:
                feats = batch["features"].to(dev, non_blocking=pin)
                ctrls = batch["controls"].to(dev, non_blocking=pin)
                dtgt = batch["delta_target_cents"].to(dev, non_blocking=pin)
                btgt = batch["note_boundaries"].to(dev, non_blocking=pin)
                ctgt = batch["note_center_delta_cents"].to(dev, non_blocking=pin)
                vm = batch["voiced_mask"].to(dev, non_blocking=pin)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                    if hasattr(model, "forward_with_logits"):
                        d_pred, b_logits, c_pred = model.forward_with_logits(feats, ctrls)
                        loss, metrics = s1_loss_fn(
                            d_pred,
                            torch.sigmoid(b_logits),
                            c_pred,
                            dtgt,
                            btgt,
                            ctgt,
                            vm,
                            boundary_logits=b_logits,
                        )
                    else:
                        d_pred, b_pred, c_pred = model(feats, ctrls)
                        loss, metrics = s1_loss_fn(d_pred, b_pred, c_pred, dtgt, btgt, ctgt, vm)

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                scaler.step(opt)
                scaler.update()
                ema.update(model)
                totals.append(metrics["total"])

            sched.step()
            train_loss = float(np.mean(totals))
            val_metrics = _evaluate_ema(ema.shadow, dl_val, s1_loss_fn, studio_clean_tracks, cfg, dev)
            rec = {"stage": 1, "epoch": epoch, "loss": train_loss, **val_metrics}
            history.append(rec)
            print(
                f"[S1 ep {epoch:02d}/{s1_epochs}] train={train_loss:.4f} "
                f"val={val_metrics['val_loss']:.4f} mae={val_metrics['val_mae_cents']:.2f}c "
                f"harm={val_metrics['intune_harm_median_cents']:.2f}c "
                f"gate={val_metrics['passed_harm_gate']}",
                flush=True,
            )

            if val_metrics["passed_harm_gate"]:
                should_save_best_s1 = (best_s1_gated_epoch == 0) or (
                    val_metrics["val_loss"] <= best_s1_val_loss
                )
            else:
                should_save_best_s1 = not (out / "best_stage1.pt").is_file()

            if should_save_best_s1:
                best_s1_val_loss = val_metrics["val_loss"]
                if val_metrics["passed_harm_gate"]:
                    best_s1_gated_epoch = epoch
                save_checkpoint(
                    out / "best_stage1.pt",
                    model,
                    ema,
                    cfg,
                    stage=1,
                    epoch=epoch,
                    val_loss=val_metrics["val_loss"],
                    extra=val_metrics,
                    drive_ckpt_dir=drive_dir,
                )
                save_checkpoint(
                    out / "best.pt",
                    model,
                    ema,
                    cfg,
                    stage=1,
                    epoch=epoch,
                    val_loss=val_metrics["val_loss"],
                    extra=val_metrics,
                    drive_ckpt_dir=drive_dir,
                )

            if epoch == s1_epochs:
                save_checkpoint(
                    out / "stage1_last.pt",
                    model,
                    ema,
                    cfg,
                    stage=1,
                    epoch=epoch,
                    val_loss=val_metrics["val_loss"],
                    extra=val_metrics,
                    drive_ckpt_dir=drive_dir,
                )

            save_checkpoint(
                latest_ckpt,
                model,
                ema,
                cfg,
                stage=1,
                epoch=epoch,
                val_loss=val_metrics["val_loss"],
                optimizer=opt,
                scheduler=sched,
                extra={
                    "best_s1_val_loss": best_s1_val_loss,
                    "best_s1_gated_epoch": best_s1_gated_epoch,
                    "best_s2_val_loss": best_s2_val_loss,
                    "history": history,
                    **val_metrics,
                },
                drive_ckpt_dir=drive_dir,
            )

    # Always reload best_stage1.pt before Stage 2 (guarding against un-converged ep <= 3 fallback)
    s2_start_ep = 1
    if s2_epochs > 0 and stage2_dir is not None and Path(stage2_dir).exists():
        ds_s2 = Stage2UnpairedRealDataset(
            shards_dir=stage2_dir,
            window_frames=cfg.audio.window_frames,
            identity_ratio=cfg.training.identity_ratio,
            seed=cfg.training.seed + 100,
            feature_dim=cfg.features.dim,
            residual_pool=residual_pool,
        )
        if len(ds_s2) > 0:
            if resume_state is not None and resume_stage == 2:
                s2_start_ep = resume_epoch + 1
            elif s1_epochs >= 10 and best_s1_gated_epoch <= 3 and (out / "stage1_last.pt").is_file():
                s1_seed = torch.load(str(out / "stage1_last.pt"), map_location=dev, weights_only=False)
                model.load_state_dict(s1_seed["model_state_dict"])
                ema.shadow.load_state_dict(s1_seed["ema_state_dict"])
                best_s1_val_loss = float(s1_seed.get("val_loss", best_s1_val_loss))
                print(
                    "[train] WARNING: best_stage1 gated only at ep <= 3; "
                    f"seeding Stage 2 from converged stage1_last.pt (val_loss={best_s1_val_loss:.4f})",
                    flush=True,
                )
            elif (out / "best_stage1.pt").is_file():
                s1_best = torch.load(str(out / "best_stage1.pt"), map_location=dev, weights_only=False)
                model.load_state_dict(s1_best["model_state_dict"])
                ema.shadow.load_state_dict(s1_best["ema_state_dict"])
                best_s1_val_loss = float(s1_best.get("val_loss", best_s1_val_loss))
                print(
                    f"[train] loaded best_stage1.pt (val_loss={best_s1_val_loss:.4f}) for Stage 2",
                    flush=True,
                )

            if s2_start_ep <= s2_epochs:
                dl_s2 = DataLoader(
                    ds_s2,
                    batch_size=min(cfg.training.batch_size, len(ds_s2)),
                    shuffle=True,
                    drop_last=False,
                    num_workers=max(0, int(num_workers)),
                    pin_memory=pin,
                )
                replay_it = [iter(dl_train)]
                opt2 = torch.optim.AdamW(
                    model.parameters(),
                    lr=cfg.training.lr_stage2,
                    weight_decay=cfg.training.weight_decay,
                )
                sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(
                    opt2, T_max=max(1, s2_epochs), eta_min=cfg.training.lr_stage2 * 0.25
                )
                teacher_s1 = copy.deepcopy(ema.shadow).to(dev).eval()
                for tp in teacher_s1.parameters():
                    tp.requires_grad_(False)
                if resume_state is not None and resume_stage == 2:
                    if "optimizer_state_dict" in resume_state:
                        opt2.load_state_dict(resume_state["optimizer_state_dict"])
                    if "scheduler_state_dict" in resume_state:
                        sched2.load_state_dict(resume_state["scheduler_state_dict"])

                val_ceiling = (
                    best_s1_val_loss * 1.03 if np.isfinite(best_s1_val_loss) else float("inf")
                )
                replay_w = float(cfg.training.stage2_replay_weight)

                for epoch in range(s2_start_ep, s2_epochs + 1):
                    model.train()
                    totals = []
                    for batch in dl_s2:
                        feats = batch["features"].to(dev, non_blocking=pin)
                        ctrls = batch["controls"].to(dev, non_blocking=pin)
                        vm = batch["voiced_mask"].to(dev, non_blocking=pin)
                        raw_midi = batch["raw_midi"].to(dev, non_blocking=pin)
                        chroma = batch["bgm_chroma"].to(dev, non_blocking=pin)
                        is_id = batch["is_identity"].to(dev, non_blocking=pin)
                        feats_corrupt = (
                            batch["features_corrupt_ref"].to(dev, non_blocking=pin)
                            if "features_corrupt_ref" in batch
                            else None
                        )
                        feats_sustain = (
                            batch["features_sustain_ref"].to(dev, non_blocking=pin)
                            if "features_sustain_ref" in batch
                            else None
                        )

                        rb = _next_batch(replay_it, dl_train)
                        r_feats = rb["features"].to(dev, non_blocking=pin)
                        r_ctrls = rb["controls"].to(dev, non_blocking=pin)
                        r_dtgt = rb["delta_target_cents"].to(dev, non_blocking=pin)
                        r_btgt = rb["note_boundaries"].to(dev, non_blocking=pin)
                        r_ctgt = rb["note_center_delta_cents"].to(dev, non_blocking=pin)
                        r_vm = rb["voiced_mask"].to(dev, non_blocking=pin)

                        opt2.zero_grad(set_to_none=True)
                        with torch.amp.autocast(dev.type, dtype=amp_dtype, enabled=use_amp):
                            loss_s2, m_s2 = s2_loss_fn(
                                model,
                                feats,
                                ctrls,
                                raw_midi,
                                chroma,
                                vm,
                                is_id,
                                teacher_model=teacher_s1,
                                features_corrupt_ref=feats_corrupt,
                                features_sustain_ref=feats_sustain,
                            )
                            if hasattr(model, "forward_with_logits"):
                                rd, rb_logits, rc_p = model.forward_with_logits(r_feats, r_ctrls)
                                loss_rep, _ = s1_loss_fn(
                                    rd,
                                    torch.sigmoid(rb_logits),
                                    rc_p,
                                    r_dtgt,
                                    r_btgt,
                                    r_ctgt,
                                    r_vm,
                                    boundary_logits=rb_logits,
                                )
                            else:
                                rd, rb_p, rc_p = model(r_feats, r_ctrls)
                                loss_rep, _ = s1_loss_fn(rd, rb_p, rc_p, r_dtgt, r_btgt, r_ctgt, r_vm)
                            loss = loss_s2 + replay_w * loss_rep

                        scaler.scale(loss).backward()
                        scaler.unscale_(opt2)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                        scaler.step(opt2)
                        scaler.update()
                        ema.update(model)
                        totals.append(float(loss.detach().item()))

                    sched2.step()
                    train_loss = float(np.mean(totals))
                    val_metrics = _evaluate_ema(ema.shadow, dl_val, s1_loss_fn, studio_clean_tracks, cfg, dev)
                    rec = {"stage": 2, "epoch": epoch, "loss": train_loss, **val_metrics}
                    history.append(rec)
                    print(
                        f"[S2 ep {epoch:02d}/{s2_epochs}] train={train_loss:.4f} "
                        f"val={val_metrics['val_loss']:.4f} mae={val_metrics['val_mae_cents']:.2f}c "
                        f"harm={val_metrics['intune_harm_median_cents']:.2f}c "
                        f"gate={val_metrics['passed_harm_gate']}",
                        flush=True,
                    )

                    save_checkpoint(
                        out / "stage2_last.pt",
                        model,
                        ema,
                        cfg,
                        stage=2,
                        epoch=epoch,
                        val_loss=val_metrics["val_loss"],
                        extra=val_metrics,
                        drive_ckpt_dir=drive_dir,
                    )

                    if (
                        val_metrics["passed_harm_gate"]
                        and val_metrics["val_loss"] <= val_ceiling
                        and val_metrics["val_loss"] <= best_s2_val_loss
                    ):
                        best_s2_val_loss = val_metrics["val_loss"]
                        save_checkpoint(
                            out / "stage2_best.pt",
                            model,
                            ema,
                            cfg,
                            stage=2,
                            epoch=epoch,
                            val_loss=val_metrics["val_loss"],
                            extra=val_metrics,
                            drive_ckpt_dir=drive_dir,
                        )
                        save_checkpoint(
                            out / "best.pt",
                            model,
                            ema,
                            cfg,
                            stage=2,
                            epoch=epoch,
                            val_loss=val_metrics["val_loss"],
                            extra=val_metrics,
                            drive_ckpt_dir=drive_dir,
                        )

                    save_checkpoint(
                        latest_ckpt,
                        model,
                        ema,
                        cfg,
                        stage=2,
                        epoch=epoch,
                        val_loss=val_metrics["val_loss"],
                        optimizer=opt2,
                        scheduler=sched2,
                        extra={
                            "best_s1_val_loss": best_s1_val_loss,
                            "best_s1_gated_epoch": best_s1_gated_epoch,
                            "best_s2_val_loss": best_s2_val_loss,
                            "history": history,
                            **val_metrics,
                        },
                        drive_ckpt_dir=drive_dir,
                    )

    summary = {
        "n_params": n_params,
        "device": str(dev),
        "warm_start": warm_start_info,
        "best_loss": float(min(best_s1_val_loss, best_s2_val_loss)),
        "best_s1_val_loss": float(best_s1_val_loss),
        "best_s2_val_loss": float(best_s2_val_loss),
        "val_source": str(val_src),
        "studio_clean_eval_count": len(studio_clean_tracks),
        "history": history,
    }
    summary_path = out / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if drive_dir is not None:
        _atomic_copy_file(summary_path, drive_dir / "train_summary.json")
    return summary
