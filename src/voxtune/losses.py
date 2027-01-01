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
    with torch.amp.autocast(pred_cents.device.type, enabled=False):
        pred_f = pred_cents.float()
        target_f = target_cents.float()
        mask_f = voiced_mask.float()
        # Center-remove to isolate modulation rather than DC offset.
        t = pred_f.shape[-1]
        if t < 16:
            return pred_f.new_tensor(0.0)
        eff_nfft = min(n_fft, 1 << int(math.floor(math.log2(t))))
        eff_nfft = max(16, eff_nfft)
        eff_hop = max(4, min(hop_length, eff_nfft // 4))

        p = pred_f * mask_f
        g = target_f * mask_f
        win = torch.hann_window(eff_nfft, dtype=torch.float32, device=pred_f.device)

        sp = torch.stft(p, n_fft=eff_nfft, hop_length=eff_hop, win_length=eff_nfft, window=win, return_complex=True)
        sg = torch.stft(g, n_fft=eff_nfft, hop_length=eff_hop, win_length=eff_nfft, window=win, return_complex=True)

        freqs = torch.fft.rfftfreq(eff_nfft, d=1.0 / frame_rate_hz).to(pred_f.device)
        band = (freqs >= low_hz) & (freqs <= high_hz)
        if not band.any():
            return pred_f.new_tensor(0.0)

        mag_p = sp.abs()[:, band, :]
        mag_g = sg.abs()[:, band, :]
        return F.l1_loss(mag_p, mag_g)


def _soft_dice_loss(
    probs: torch.Tensor, targets: torch.Tensor, eps: float = 1.0
) -> torch.Tensor:
    """1D soft Dice loss per sequence to calibrate sparse 100 Hz onset probabilities."""
    inter = (probs * targets).sum(dim=-1)
    denom = probs.sum(dim=-1) + targets.sum(dim=-1)
    return (1.0 - (2.0 * inter + eps) / (denom + eps)).mean()


def _masked_smooth_1d(x: torch.Tensor, mask: torch.Tensor, win_len: int = 35) -> torch.Tensor:
    """Voiced-masked normalized Hann low-pass average for sustained note DC loss."""
    t = int(x.shape[-1])
    k = min(int(win_len) | 1, t if t % 2 == 1 else max(1, t - 1))
    if k < 3:
        return x * mask
    pad = k // 2
    w = torch.hann_window(k, dtype=torch.float32, device=x.device)
    w = (w / w.sum().clamp_min(1e-8)).view(1, 1, k)
    num = F.conv1d((x * mask).unsqueeze(1), w, padding=pad)
    den = F.conv1d(mask.unsqueeze(1), w, padding=pad).clamp_min(1e-3)
    return (num / den).squeeze(1) * mask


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
        *,
        boundary_logits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        with torch.amp.autocast(delta_pred.device.type, enabled=False):
            dp = delta_pred.float()
            bp = boundary_pred.float()
            cp = center_pred.float()
            dt = delta_target.float()
            bt = boundary_target.float()
            ct = center_target.float()
            vm = (voiced_mask.float() > 0.5).to(torch.float32)

            # 1. Expressive Huber loss on delta_cents
            l_huber = _masked_huber(dp, dt, vm, delta=self.cfg.huber_delta_cents)

            # 2. First and second temporal derivative losses (Δ / Δ²) on contiguous voiced frames
            if dp.shape[1] >= 2:
                m1 = vm[:, 1:] * vm[:, :-1]
                dp1 = dp[:, 1:] - dp[:, :-1]
                dt1 = dt[:, 1:] - dt[:, :-1]
                l_vel = _masked_huber(dp1, dt1, m1, delta=10.0)
            else:
                l_vel = dp.new_tensor(0.0)

            if dp.shape[1] >= 3:
                m2 = vm[:, 2:] * vm[:, 1:-1] * vm[:, :-2]
                dp2 = (dp[:, 2:] - dp[:, 1:-1]) - (dp[:, 1:-1] - dp[:, :-2])
                dt2 = (dt[:, 2:] - dt[:, 1:-1]) - (dt[:, 1:-1] - dt[:, :-2])
                l_acc = _masked_huber(dp2, dt2, m2, delta=8.0)
            else:
                l_acc = dp.new_tensor(0.0)

            # 3. Vibrato-band 1D-STFT spectrum loss
            l_vib = _vibrato_stft_loss(dp, dt, vm)

            # 4. Note boundary loss (pos-weighted BCEWithLogits + optional Soft-Dice in FP32)
            bt_c = bt.clamp(0.0, 1.0)
            logits = (
                boundary_logits.float()
                if boundary_logits is not None
                else torch.logit(bp.clamp(1e-5, 1.0 - 1e-5))
            )
            pos_w = logits.new_tensor(float(self.cfg.boundary_pos_weight))
            l_bce = F.binary_cross_entropy_with_logits(logits, bt_c, pos_weight=pos_w)
            probs = torch.sigmoid(logits) if boundary_logits is not None else bp.clamp(0.0, 1.0)
            if float(self.cfg.boundary_dice_weight) > 0.0:
                l_bnd = l_bce + float(self.cfg.boundary_dice_weight) * _soft_dice_loss(probs, bt_c)
            else:
                l_bnd = l_bce

            # 5. Note center delta Huber loss
            l_ctr = _masked_huber(cp, ct, vm, delta=self.cfg.huber_delta_cents)

            # 6. Sustained note DC consistency loss (prevents under-correction on 15-60c detune)
            if float(self.cfg.dc_weight) > 0.0 and dp.shape[1] >= 5:
                dp_dc = _masked_smooth_1d(dp, vm, win_len=35)
                dt_dc = _masked_smooth_1d(dt, vm, win_len=35)
                l_dc = _masked_huber(dp_dc, dt_dc, vm, delta=10.0)
            else:
                l_dc = dp.new_tensor(0.0)

            total = (
                l_huber
                + self.cfg.vel_weight * l_vel
                + self.cfg.acc_weight * l_acc
                + self.cfg.vibrato_weight * l_vib
                + self.cfg.boundary_weight * l_bnd
                + self.cfg.center_weight * l_ctr
                + float(self.cfg.dc_weight) * l_dc
            )
        metrics = {
            "total": float(total.detach().item()),
            "huber": float(l_huber.detach().item()),
            "vel": float(l_vel.detach().item()),
            "acc": float(l_acc.detach().item()),
            "vibrato": float(l_vib.detach().item()),
            "boundary": float(l_bnd.detach().item()),
            "center": float(l_ctr.detach().item()),
            "dc": float(l_dc.detach().item()),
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
        *,
        teacher_model: nn.Module | None = None,
        features_corrupt_ref: torch.Tensor | None = None,
        features_sustain_ref: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        delta1, bnd1, ctr1 = model(features, controls)
        with torch.amp.autocast(features.device.type, enabled=False):
            feats2 = apply_delta_to_features(features.float(), delta1.float())
        delta2, _, _ = model(feats2.to(features.dtype), controls)
        bnd_ref: torch.Tensor | None = None
        if teacher_model is not None:
            with torch.no_grad():
                _, bnd_ref, _ = teacher_model(features, controls)

        corrupt_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if float(self.cfg.ref_invariance_weight) > 0.0 and features_corrupt_ref is not None:
            corrupt_out = model(features_corrupt_ref, controls)

        sustain_out: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        if float(self.cfg.sustain_tv_weight) > 0.0 and features_sustain_ref is not None:
            sustain_out = model(features_sustain_ref, controls)

        with torch.amp.autocast(features.device.type, enabled=False):
            d1 = delta1.float()
            b1 = bnd1.float()
            c1 = ctr1.float()
            d2 = delta2.float()
            rm = raw_midi.float()
            ch = bgm_chroma.float()
            vm = (voiced_mask.float() > 0.5).to(torch.float32)
            id_t = is_identity.float() if is_identity is not None else None
            corrected_midi = rm + d1 / 100.0

            # 1. Harmonic chroma alignment: reward high chord affinity at corrected pitch class.
            pcs = torch.arange(12, dtype=torch.float32, device=d1.device).view(1, 1, 12)
            dist = torch.remainder(corrected_midi.unsqueeze(-1) - pcs + 6.0, 12.0) - 6.0
            soft_pc = torch.exp(-0.5 * (dist / 0.35) ** 2)
            chroma_norm = ch.clamp_min(0.0)
            chroma_sum = chroma_norm.sum(dim=-1, keepdim=True)
            has_bgm = (chroma_sum.squeeze(-1) > 1e-6).to(torch.float32) * vm
            chroma_dist = chroma_norm / chroma_sum.clamp_min(1e-6)
            affinity = (soft_pc * chroma_dist).sum(dim=-1)
            l_chroma = ((1.0 - affinity) * has_bgm).sum() / has_bgm.sum().clamp_min(1.0)

            # 2. Micro-expression preservation: keep vibrato/jitter velocity intact (penalize over-flattening).
            l_micro = _vibrato_stft_loss(d1, torch.zeros_like(d1), vm)

            # 3. Idempotency: f(p + f(p)) -> 0
            l_idem = _masked_huber(d2, torch.zeros_like(d2), vm, delta=10.0)

            # 4. Studio zero-harm on clean identity tracks
            if id_t is not None and bool((id_t > 0.5).any()):
                id_mask = vm * id_t.unsqueeze(1)
                l_id = (d1.abs() * id_mask).sum() / id_mask.sum().clamp_min(1.0)
            else:
                l_id = d1.new_tensor(0.0)

            # 5. Preserve Stage-1 onset detector via teacher consistency (avoid crushing probs toward 0)
            if bnd_ref is not None:
                l_bnd_reg = F.mse_loss(b1, bnd_ref.float())
            else:
                l_bnd_reg = (b1 ** 2).mean()

            # 6. Temporal smoothness & excursion penalty to prevent triad-snapping passing tones
            if d1.shape[1] >= 2:
                m1 = vm[:, 1:] * vm[:, :-1]
                dp1 = d1[:, 1:] - d1[:, :-1]
                l_smooth = _masked_huber(dp1, torch.zeros_like(dp1), m1, delta=5.0)
            else:
                l_smooth = d1.new_tensor(0.0)
            l_excursion = (F.relu(d1.abs() - 135.0) * vm).sum() / vm.sum().clamp_min(1.0)

            # 7. Unsupervised Counterfactual Reference Invariance (L_ref_inv):
            # corrupt/asynchronous/harmony/bleed real stem residuals must collapse back to noref anchor.
            if corrupt_out is not None:
                d_cor = corrupt_out[0].float()
                c_cor = corrupt_out[2].float()
                l_ref_inv = _masked_huber(d_cor, d1.detach(), vm, delta=8.0) + 0.5 * _masked_huber(
                    c_cor, c1.detach(), vm, delta=8.0
                )
            else:
                l_ref_inv = d1.new_tensor(0.0)

            # 8. Unsupervised Sustained-Plateau Target Note-Center TV Invariance (L_sustain):
            # steady sustained singer notes must maintain flat target note centers across ref sighs/dropouts.
            if float(self.cfg.sustain_tv_weight) > 0.0 and d1.shape[1] >= 2:
                c_sus = sustain_out[2].float() if sustain_out is not None else c1
                b_sus = sustain_out[1].float() if sustain_out is not None else b1
                c_target = rm + c_sus / 100.0
                tau_v = max(float(self.cfg.sustain_vel_tau_st), 1e-3)
                vel_abs = (rm[:, 1:] - rm[:, :-1]).abs()
                w_steady = (
                    vm[:, 1:]
                    * vm[:, :-1]
                    * (1.0 - b_sus[:, 1:].detach()).clamp(0.0, 1.0)
                    * torch.exp(-vel_abs / tau_v)
                )
                center_step_cents = (c_target[:, 1:] - c_target[:, :-1]).abs() * 100.0
                l_sustain = (center_step_cents * w_steady).sum() / w_steady.sum().clamp_min(1.0)
            else:
                l_sustain = d1.new_tensor(0.0)

            total = (
                self.cfg.chroma_weight * l_chroma
                + self.cfg.micro_expr_weight * l_micro
                + self.cfg.idempotency_weight * l_idem
                + self.cfg.identity_harm_weight * l_id
                + self.cfg.boundary_reg_weight * l_bnd_reg
                + 0.15 * l_smooth
                + 0.25 * l_excursion
                + float(self.cfg.ref_invariance_weight) * l_ref_inv
                + float(self.cfg.sustain_tv_weight) * l_sustain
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
            "ref_inv": float(l_ref_inv.detach().item()),
            "sustain_tv": float(l_sustain.detach().item()),
        }
        return total, metrics
