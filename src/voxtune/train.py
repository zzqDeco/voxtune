"""2-stage VoxTune trainer (Stage 1 supervised + Stage 2 unpaired real) with FP32 EMA & AMP."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from voxtune.config import VoxTuneConfig
from voxtune.dataset import Stage2UnpairedRealDataset, VoxTuneShardDataset
from voxtune.losses import Stage1Loss, Stage2UnpairedLoss
from voxtune.model import build_model, count_parameters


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


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    ema: ModelEMA,
    cfg: VoxTuneConfig,
    stage: int,
    epoch: int,
    val_loss: float,
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "stage": stage,
            "epoch": epoch,
            "val_loss": float(val_loss),
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.shadow.state_dict(),
            "config": cfg.to_dict(),
        },
        str(p),
    )


def train_pipeline(
    cfg: VoxTuneConfig,
    corpus_dir: str | Path,
    out_dir: str | Path,
    stage2_dir: str | Path | None = None,
    device: str | None = None,
    stage1_epochs: int | None = None,
    stage2_epochs: int | None = None,
) -> dict[str, Any]:
    """Run Stage 1 supervised training followed by optional Stage 2 unpaired fine-tuning."""
    seed_everything(cfg.training.seed)
    dev = select_device(device)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg).to(dev)
    ema = ModelEMA(model, decay=cfg.training.ema_decay)
    n_params = count_parameters(model)

    use_amp = bool(cfg.training.amp and dev.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ds_train = VoxTuneShardDataset(
        corpus_dir=corpus_dir,
        window_frames=cfg.audio.window_frames,
        identity_ratio=cfg.training.identity_ratio,
        ref_dropout_prob=cfg.features.ref_dropout_prob,
        is_train=True,
        seed=cfg.training.seed,
    )
    if len(ds_train) == 0:
        raise ValueError(f"No .npz shards found in {corpus_dir}")

    dl_train = DataLoader(
        ds_train,
        batch_size=min(cfg.training.batch_size, len(ds_train)),
        shuffle=True,
        drop_last=False,
    )

    s1_epochs = cfg.training.stage1_epochs if stage1_epochs is None else int(stage1_epochs)
    s2_epochs = cfg.training.stage2_epochs if stage2_epochs is None else int(stage2_epochs)
    s1_loss_fn = Stage1Loss(cfg.training.stage1_loss)
    s2_loss_fn = Stage2UnpairedLoss(cfg.training.stage2_loss)

    history: list[dict[str, Any]] = []
    best_loss = float("inf")

    # Stage 1: Supervised De-Sim training
    if s1_epochs > 0:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.training.lr_stage1,
            weight_decay=cfg.training.weight_decay,
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, s1_epochs))
        for epoch in range(1, s1_epochs + 1):
            model.train()
            totals = []
            for batch in dl_train:
                feats = batch["features"].to(dev)
                ctrls = batch["controls"].to(dev)
                dtgt = batch["delta_target_cents"].to(dev)
                btgt = batch["note_boundaries"].to(dev)
                ctgt = batch["note_center_delta_cents"].to(dev)
                vm = batch["voiced_mask"].to(dev)

                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(dev.type, enabled=use_amp):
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
            ep_loss = float(np.mean(totals))
            history.append({"stage": 1, "epoch": epoch, "loss": ep_loss})
            if ep_loss <= best_loss:
                best_loss = ep_loss
                save_checkpoint(out / "best.pt", model, ema, cfg, stage=1, epoch=epoch, val_loss=ep_loss)

    # Stage 2: Unpaired real & idempotency fine-tuning
    if s2_epochs > 0 and stage2_dir is not None and Path(stage2_dir).exists():
        ds_s2 = Stage2UnpairedRealDataset(
            shards_dir=stage2_dir,
            window_frames=cfg.audio.window_frames,
            identity_ratio=cfg.training.identity_ratio,
            seed=cfg.training.seed + 100,
        )
        if len(ds_s2) > 0:
            dl_s2 = DataLoader(
                ds_s2,
                batch_size=min(cfg.training.batch_size, len(ds_s2)),
                shuffle=True,
                drop_last=False,
            )
            opt2 = torch.optim.AdamW(
                model.parameters(),
                lr=cfg.training.lr_stage2,
                weight_decay=cfg.training.weight_decay,
            )
            sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=max(1, s2_epochs))
            for epoch in range(1, s2_epochs + 1):
                model.train()
                totals = []
                for batch in dl_s2:
                    feats = batch["features"].to(dev)
                    ctrls = batch["controls"].to(dev)
                    vm = batch["voiced_mask"].to(dev)
                    raw_midi = batch["raw_midi"].to(dev)
                    chroma = batch["bgm_chroma"].to(dev)
                    is_id = batch["is_identity"].to(dev)

                    opt2.zero_grad(set_to_none=True)
                    with torch.amp.autocast(dev.type, enabled=use_amp):
                        loss, metrics = s2_loss_fn(model, feats, ctrls, raw_midi, chroma, vm, is_id)
                    scaler.scale(loss).backward()
                    scaler.unscale_(opt2)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
                    scaler.step(opt2)
                    scaler.update()
                    ema.update(model)
                    totals.append(metrics["total"])

                sched2.step()
                ep_loss = float(np.mean(totals))
                history.append({"stage": 2, "epoch": epoch, "loss": ep_loss})
                save_checkpoint(out / "stage2_last.pt", model, ema, cfg, stage=2, epoch=epoch, val_loss=ep_loss)

    summary = {
        "n_params": n_params,
        "device": str(dev),
        "best_loss": best_loss,
        "history": history,
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
