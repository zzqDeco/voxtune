"""Stage 1 supervised and Stage 2 unpaired/idempotency loss functions."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from voxtune.config import Stage1LossConfig, Stage2LossConfig
from voxtune.features import (
    IDX_ACC_ST,
    IDX_CHROMA_END,
    IDX_CHROMA_START,
    IDX_COS_MIDI,
    IDX_NORM_MIDI,
    IDX_REF_CONF,
    IDX_REF_DELTA_NORM,
    IDX_REGISTER_REL,
    IDX_REL_CHROMA_END,
    IDX_REL_CHROMA_START,
    IDX_SIN_MIDI,
    IDX_VEL_ST,
    IDX_VOICED_MASK,
    compute_relative_chroma,
)


def _masked_huber(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, delta: float = 15.0
) -> torch.Tensor:
    loss = F.huber_loss(pred, target, reduction="none", delta=delta)
    denom = mask.sum().clamp_min(1.0)
    return (loss * mask).sum() / denom


def _vibrato_stft_loss(
    pred_cents: torch.Tensor,
    target_cents: torch.Tensor,
    voiced_mask: torch.Tensor,
    frame_rate_hz: float = 100.0,
    low_hz: float = 4.0,
    high_hz: float = 8.5,
    n_fft: int = 128,
    hop_length: int = 32,
) -> torch.Tensor:
    """Compare modulation energy in the 4.0-8.5 Hz vibrato band via 1D-STFT."""
    # Center-remove to isolate modulation rather than DC offset.
    t = pred_cents.shape[-1]
    if t < 16:
        return pred_cents.new_tensor(0.0)
    eff_nfft = min(n_fft, 1 << int(math.floor(math.log2(t))))
    eff_nfft = max(16, eff_nfft)
    eff_hop = max(4, min(hop_length, eff_nfft // 4))

    p = pred_cents * voiced_mask
    g = target_cents * voiced_mask
    win = torch.hann_window(eff_nfft, dtype=pred_cents.dtype, device=pred_cents.device)

    sp = torch.stft(p, n_fft=eff_nfft, hop_length=eff_hop, win_length=eff_nfft, window=win, return_complex=True)
    sg = torch.stft(g, n_fft=eff_nfft, hop_length=eff_hop, win_length=eff_nfft, window=win, return_complex=True)

    freqs = torch.fft.rfftfreq(eff_nfft, d=1.0 / frame_rate_hz).to(pred_cents.device)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not band.any():
        return pred_cents.new_tensor(0.0)

    mag_p = sp.abs()[:, band, :]
    mag_g = sg.abs()[:, band, :]
    return F.l1_loss(mag_p, mag_g)


class Stage1Loss(nn.Module):
    """Stage 1 supervised expressive pitch correction & note segmentation loss."""

    def __init__(self, cfg: Stage1LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Stage1LossConfig()

    def forward(
        self,
        delta_pred: torch.Tensor,
        boundary_pred: torch.Tensor,
        center_pred: torch.Tensor,
        delta_target: torch.Tensor,
        boundary_target: torch.Tensor,
        center_target: torch.Tensor,
        voiced_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        vm = (voiced_mask > 0.5).to(delta_pred.dtype)

        # 1. Expressive Huber loss on delta_cents
        l_huber = _masked_huber(delta_pred, delta_target, vm, delta=self.cfg.huber_delta_cents)

        # 2. First and second temporal derivative losses (Δ / Δ²) on contiguous voiced frames
        if delta_pred.shape[1] >= 2:
            m1 = vm[:, 1:] * vm[:, :-1]
            dp1 = delta_pred[:, 1:] - delta_pred[:, :-1]
            dt1 = delta_target[:, 1:] - delta_target[:, :-1]
            l_vel = _masked_huber(dp1, dt1, m1, delta=10.0)
        else:
            l_vel = delta_pred.new_tensor(0.0)

        if delta_pred.shape[1] >= 3:
            m2 = vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]
            dp2 = (delta_pred[:, 2:] - delta_pred[:, 1:-1]) - (delta_pred[:, 1:-1] - delta_pred[:, :-2])
            dt2 = (delta_target[:, 2:] - delta_target[:, 1:-1]) - (delta_target[:, 1:-1] - delta_target[:, :-2])
            l_acc = _masked_huber(dp2, dt2, m2, delta=8.0)
        else:
            l_acc = delta_pred.new_tensor(0.0)

        # 3. Vibrato-band 1D-STFT spectrum loss
        l_vib = _vibrato_stft_loss(delta_pred, delta_target, vm)

        # 4. Note boundary BCE loss (clamped for AMP safety)
        b_clamped = boundary_pred.clamp(1e-5, 1.0 - 1e-5)
        l_bnd = F.binary_cross_entropy(b_clamped, boundary_target.clamp(0.0, 1.0))

        # 5. Note center delta Huber loss
        l_ctr = _masked_huber(center_pred, center_target, vm, delta=self.cfg.huber_delta_cents)

        total = (
            l_huber
            + self.cfg.vel_weight * l_vel
            + self.cfg.acc_weight * l_acc
            + self.cfg.vibrato_weight * l_vib
            + self.cfg.boundary_weight * l_bnd
            + self.cfg.center_weight * l_ctr
        )
        metrics = {
            "total": float(total.detach().item()),
            "huber": float(l_huber.detach().item()),
            "vel": float(l_vel.detach().item()),
            "acc": float(l_acc.detach().item()),
            "vibrato": float(l_vib.detach().item()),
            "boundary": float(l_bnd.detach().item()),
            "center": float(l_ctr.detach().item()),
        }
        return total, metrics


def apply_delta_to_features(
    features: torch.Tensor, delta_cents: torch.Tensor, ref_delta_scale_st: float = 3.0
) -> torch.Tensor:
    """Differentiably shift feature tensor `[B, T, 36]` by `delta_cents` `[B, T]` for idempotency."""
    delta_st = delta_cents / 100.0
    vm = features[:, :, IDX_VOICED_MASK]
    raw_midi = features[:, :, IDX_NORM_MIDI] * 12.0 + 60.0
    new_midi = torch.where(vm > 0.5, raw_midi + delta_st, torch.zeros_like(raw_midi))

    updated = features.clone()
    updated[:, :, IDX_NORM_MIDI] = torch.where(
        vm > 0.5, (new_midi - 60.0) / 12.0, torch.zeros_like(new_midi)
    )
    updated[:, :, IDX_REGISTER_REL] = torch.where(
        vm > 0.5, features[:, :, IDX_REGISTER_REL] + delta_st / 12.0, torch.zeros_like(new_midi)
    )

    # Update vel & acc differentiably on contiguous voiced frames
    if features.shape[1] >= 2:
        c1 = (vm[:, 1:] > 0.5) & (vm[:, :-1] > 0.5)
        vel_new = torch.where(
            c1,
            (new_midi[:, 1:] - new_midi[:, :-1]).clamp(-2.0, 2.0),
            torch.zeros_like(new_midi[:, 1:]),
        )
        updated[:, 1:, IDX_VEL_ST] = vel_new
        updated[:, 0, IDX_VEL_ST] = 0.0
    if features.shape[1] >= 3:
        c2 = (vm[:, 2:] > 0.5) & (vm[:, 1:-1] > 0.5) & (vm[:, :-2] > 0.5)
        v = updated[:, :, IDX_VEL_ST]
        acc_new = torch.where(
            c2,
            (v[:, 2:] - v[:, 1:-1]).clamp(-2.0, 2.0),
            torch.zeros_like(new_midi[:, 2:]),
        )
        updated[:, 2:, IDX_ACC_ST] = acc_new
        updated[:, :2, IDX_ACC_ST] = 0.0

    angle = 2.0 * math.pi * new_midi
    updated[:, :, IDX_SIN_MIDI] = torch.where(vm > 0.5, torch.sin(angle), torch.zeros_like(new_midi))
    updated[:, :, IDX_COS_MIDI] = torch.where(vm > 0.5, torch.cos(angle), torch.zeros_like(new_midi))

    # Recompute pitch-relative chroma affinity differentiably using soft linear sampling
    chroma = features[:, :, IDX_CHROMA_START:IDX_CHROMA_END]
    updated[:, :, IDX_REL_CHROMA_START:IDX_REL_CHROMA_END] = compute_relative_chroma_diff(
        new_midi, chroma, vm
    )

    # Update ref_delta_norm when reference is active
    has_ref = features[:, :, IDX_REF_CONF] > 0.0
    ref_delta_new = (features[:, :, IDX_REF_DELTA_NORM] - delta_st / ref_delta_scale_st).clamp(-1.0, 1.0)
    updated[:, :, IDX_REF_DELTA_NORM] = torch.where(
        has_ref & (vm > 0.5), ref_delta_new, torch.zeros_like(ref_delta_new)
    )
    return updated


def compute_relative_chroma_diff(
    midi: torch.Tensor,
    chroma: torch.Tensor,
    voiced_mask: torch.Tensor,
) -> torch.Tensor:
    """Float32 differentiable version of pitch-relative chroma affinity for Stage 2 losses."""
    offsets = torch.arange(-5, 7, dtype=midi.dtype, device=midi.device).view(1, 1, 12)
    q = torch.remainder(midi.unsqueeze(-1) + offsets, 12.0)
    i0 = torch.floor(q).long() % 12
    i1 = (i0 + 1) % 12
    frac = q - torch.floor(q)
    v0 = torch.gather(chroma, dim=-1, index=i0)
    v1 = torch.gather(chroma, dim=-1, index=i1)
    rel = (1.0 - frac) * v0 + frac * v1
    return rel * (voiced_mask > 0.5).to(midi.dtype).unsqueeze(-1)


class Stage2UnpairedLoss(nn.Module):
    """Stage 2 unpaired real fine-tuning loss: harmonic chroma + micro-expression + idempotency."""

    def __init__(self, cfg: Stage2LossConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or Stage2LossConfig()

    def forward(
        self,
        model: nn.Module,
        features: torch.Tensor,
        controls: torch.Tensor,
        raw_midi: torch.Tensor,
        bgm_chroma: torch.Tensor,
        voiced_mask: torch.Tensor,
        is_identity: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        delta1, bnd1, _ = model(features, controls)
        vm = (voiced_mask > 0.5).to(delta1.dtype)
        corrected_midi = raw_midi + delta1 / 100.0

        # 1. Harmonic chroma alignment: reward high chord affinity at corrected pitch class.
        pcs = torch.arange(12, dtype=delta1.dtype, device=delta1.device).view(1, 1, 12)
        dist = torch.remainder(corrected_midi.unsqueeze(-1) - pcs + 6.0, 12.0) - 6.0
        soft_pc = torch.exp(-0.5 * (dist / 0.35) ** 2)
        chroma_norm = bgm_chroma.clamp_min(0.0)
        chroma_sum = chroma_norm.sum(dim=-1, keepdim=True)
        has_bgm = (chroma_sum.squeeze(-1) > 1e-6).to(delta1.dtype) * vm
        chroma_dist = chroma_norm / chroma_sum.clamp_min(1e-6)
        affinity = (soft_pc * chroma_dist).sum(dim=-1)
        l_chroma = ((1.0 - affinity) * has_bgm).sum() / has_bgm.sum().clamp_min(1.0)

        # 2. Micro-expression preservation: keep vibrato/jitter velocity intact (penalize over-flattening).
        l_micro = _vibrato_stft_loss(
            delta1, torch.zeros_like(delta1), vm
        )

        # 3. Idempotency: f(p + f(p)) -> 0
        feats2 = apply_delta_to_features(features, delta1)
        delta2, _, _ = model(feats2, controls)
        l_idem = _masked_huber(delta2, torch.zeros_like(delta2), vm, delta=10.0)

        # 4. Studio zero-harm on clean identity tracks
        if is_identity is not None and bool((is_identity > 0.5).any()):
            id_mask = vm * is_identity.unsqueeze(1)
            l_id = (delta1.abs() * id_mask).sum() / id_mask.sum().clamp_min(1.0)
        else:
            l_id = delta1.new_tensor(0.0)

        # 5. Mild sparsity regularizer on note boundary probs
        l_bnd_reg = (bnd1 ** 2).mean()

        # 6. Temporal smoothness & excursion penalty to prevent triad-snapping passing tones
        if delta1.shape[1] >= 2:
            m1 = vm[:, 1:] * vm[:, :-1]
            dp1 = delta1[:, 1:] - delta1[:, :-1]
            l_smooth = _masked_huber(dp1, torch.zeros_like(dp1), m1, delta=5.0)
        else:
            l_smooth = delta1.new_tensor(0.0)
        l_excursion = (F.relu(delta1.abs() - 135.0) * vm).sum() / vm.sum().clamp_min(1.0)

        total = (
            self.cfg.chroma_weight * l_chroma
            + self.cfg.micro_expr_weight * l_micro
            + self.cfg.idempotency_weight * l_idem
            + self.cfg.identity_harm_weight * l_id
            + self.cfg.boundary_reg_weight * l_bnd_reg
            + 0.15 * l_smooth
            + 0.25 * l_excursion
        )
        metrics = {
            "total": float(total.detach().item()),
            "chroma": float(l_chroma.detach().item()),
            "micro_expr": float(l_micro.detach().item()),
            "idempotency": float(l_idem.detach().item()),
            "identity_harm": float(l_id.detach().item()),
            "boundary_reg": float(l_bnd_reg.detach().item()),
            "smooth": float(l_smooth.detach().item()),
            "excursion": float(l_excursion.detach().item()),
        }
        return total, metrics
