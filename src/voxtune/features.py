"""36-dim 100 Hz feature contract with transposition-equivariant relative chroma."""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn.functional as F

FEATURE_DIM = 36
FEATURE_DIM_V12 = 40
CONTROLS_DIM = 4
DEFAULT_CHROMA_OFFSETS: tuple[int, ...] = (-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6)

# Canonical feature channel indices
IDX_NORM_MIDI = 0
IDX_REGISTER_REL = 1
IDX_VOICED_MASK = 2
IDX_FCPE_CONF = 3
IDX_VEL_ST = 4
IDX_ACC_ST = 5
IDX_SIN_MIDI = 6
IDX_COS_MIDI = 7
IDX_LOG_RMS_NORM = 8
IDX_SIBILANT_PROB = 9
IDX_CHROMA_START = 10
IDX_CHROMA_END = 22
IDX_REL_CHROMA_START = 22
IDX_REL_CHROMA_END = 34
IDX_REF_DELTA_NORM = 34
IDX_REF_CONF = 35
IDX_REF_LOG_RMS_NORM = 36
IDX_REF_SIB_PROB = 37
IDX_REF_VEL_ST = 38
IDX_REF_CHROMA_AFFINITY = 39


def hz_to_midi(f0_hz: torch.Tensor) -> torch.Tensor:
    """Convert Hz to MIDI note number; non-positive/non-finite entries become 0.0."""
    f = f0_hz.to(torch.float32)
    valid = (f > 0.0) & torch.isfinite(f)
    safe = torch.where(valid, f, torch.ones_like(f))
    midi = 69.0 + 12.0 * torch.log2(safe / 440.0)
    return torch.where(valid, midi, torch.zeros_like(midi))


def midi_to_hz(midi: torch.Tensor) -> torch.Tensor:
    """Convert MIDI note number to Hz; non-positive/non-finite entries become 0.0."""
    m = midi.to(torch.float32)
    valid = (m > 0.0) & torch.isfinite(m)
    hz = 440.0 * torch.pow(2.0, (m - 69.0) / 12.0)
    return torch.where(valid, hz, torch.zeros_like(hz))


def compute_relative_chroma(
    raw_midi: torch.Tensor,
    bgm_chroma_12d: torch.Tensor,
    voiced_mask: torch.Tensor,
    offsets: Sequence[int] = DEFAULT_CHROMA_OFFSETS,
) -> torch.Tensor:
    """Pitch-relative transposition-equivariant chroma affinity via linear interpolation.

    Samples `bgm_chroma_12d` continuously at `(raw_midi + offset) mod 12.0` for
    each offset in `[-5, -4, -3, -2, -1, 0, +1, +2, +3, +4, +5, +6]`.
    Zeroed on unvoiced frames.

    Supports both unbatched `[T]` / `[T, 12]` and batched `[B, T]` / `[B, T, 12]`.
    """
    unbatched = raw_midi.ndim == 1
    if unbatched:
        midi = raw_midi.unsqueeze(0)
        chroma = bgm_chroma_12d.unsqueeze(0)
        mask = voiced_mask.unsqueeze(0)
    else:
        midi = raw_midi
        chroma = bgm_chroma_12d
        mask = voiced_mask

    # Compute in float64 to preserve <1e-6 equivariance even at high MIDI values,
    # then cast back to float32.
    midi64 = midi.to(torch.float64)
    chroma64 = chroma.to(torch.float64)
    off = torch.tensor(list(offsets), dtype=torch.float64, device=midi.device).view(1, 1, -1)

    query = torch.remainder(midi64.unsqueeze(-1) + off, 12.0)  # [B, T, 12]
    i0 = torch.floor(query).long() % 12
    i1 = (i0 + 1) % 12
    frac = query - torch.floor(query)

    v0 = torch.gather(chroma64, dim=-1, index=i0)
    v1 = torch.gather(chroma64, dim=-1, index=i1)
    rel = (1.0 - frac) * v0 + frac * v1

    rel = rel * (mask > 0.5).to(torch.float64).unsqueeze(-1)
    rel32 = torch.nan_to_num(rel.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return rel32.squeeze(0) if unbatched else rel32


def compute_rms_and_sibilance(
    waveform: torch.Tensor,
    sample_rate: int = 48000,
    hop_length: int = 480,
    n_frames: int | None = None,
    sibilant_low_hz: float = 3800.0,
    sibilant_high_hz: float = 16000.0,
    voice_low_hz: float = 110.0,
    voice_high_hz: float = 3200.0,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-frame 10 ms Hann log_rms_norm in [-1, 1] and sibilant_prob in [0, 1]."""
    if waveform.ndim == 2:
        mono = waveform.mean(dim=0)
    elif waveform.ndim == 1:
        mono = waveform
    else:
        raise ValueError(f"Expected 1-D or 2-D waveform, got {tuple(waveform.shape)}")

    mono = torch.nan_to_num(mono.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    device = mono.device

    win_len = hop_length  # 10 ms @ 48 kHz = 480 samples
    n_fft = 1024
    if mono.numel() < n_fft:
        mono_pad = F.pad(mono, (0, n_fft - mono.numel()))
    else:
        mono_pad = mono

    hann_rms = torch.hann_window(win_len, dtype=torch.float32, device=device)
    hann_norm = hann_rms / hann_rms.sum().clamp_min(eps)
    pad_rms = win_len // 2
    sq = F.pad(mono_pad ** 2, (pad_rms, pad_rms)).view(1, 1, -1)
    win_energy = F.conv1d(sq, hann_norm.view(1, 1, win_len), stride=hop_length).view(-1)
    rms = torch.sqrt(win_energy.clamp_min(eps))
    rms_db = 20.0 * torch.log10(rms.clamp_min(1e-6))

    # Normalize against active utterance P90 dB into [-1.0, 1.0] (40 dB dynamic span).
    active = rms_db > -60.0
    if active.any():
        p90 = torch.quantile(rms_db[active], 0.90)
    else:
        p90 = torch.tensor(-20.0, dtype=torch.float32, device=device)
    log_rms_norm = torch.clamp((rms_db - p90) / 20.0 + 0.5, -1.0, 1.0)

    # Sibilance probability from energy ratio: 3.8-16 kHz / (0.11-3.2 kHz).
    hann_stft = torch.hann_window(n_fft, dtype=torch.float32, device=device)
    spec = torch.stft(
        mono_pad,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=hann_stft,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    power = spec.real ** 2 + spec.imag ** 2  # [F, T]
    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate)).to(device)
    sib_mask = (freqs >= sibilant_low_hz) & (freqs <= sibilant_high_hz)
    vox_mask = (freqs >= voice_low_hz) & (freqs <= voice_high_hz)
    e_sib = power[sib_mask].sum(dim=0)
    e_vox = power[vox_mask].sum(dim=0)
    ratio = e_sib / (e_sib + e_vox + eps)
    sibilant_prob = torch.clamp(ratio, 0.0, 1.0)

    if n_frames is not None:
        log_rms_norm = _align_1d(log_rms_norm, n_frames)
        sibilant_prob = _align_1d(sibilant_prob, n_frames)
    else:
        t = min(log_rms_norm.shape[0], sibilant_prob.shape[0])
        log_rms_norm = log_rms_norm[:t]
        sibilant_prob = sibilant_prob[:t]

    return (
        torch.nan_to_num(log_rms_norm, nan=0.0, posinf=1.0, neginf=-1.0),
        torch.nan_to_num(sibilant_prob, nan=0.0, posinf=1.0, neginf=0.0),
    )


def _align_1d(x: torch.Tensor, target_len: int) -> torch.Tensor:
    if x.shape[0] > target_len:
        return x[:target_len]
    if x.shape[0] < target_len:
        return F.pad(x, (0, target_len - x.shape[0]))
    return x


def octave_fold_ref(ref_midi: torch.Tensor, raw_midi: torch.Tensor) -> torch.Tensor:
    """Fold reference MIDI into the nearest octave of raw_midi."""
    return ref_midi - 12.0 * torch.round((ref_midi - raw_midi) / 12.0)


def extract_features_100hz(
    f0_hz: torch.Tensor,
    fcpe_conf: torch.Tensor,
    bgm_chroma_12d: torch.Tensor | None = None,
    log_rms_norm: torch.Tensor | None = None,
    sibilant_prob: torch.Tensor | None = None,
    ref_f0_hz: torch.Tensor | None = None,
    ref_conf: torch.Tensor | None = None,
    singer_p75_midi: float | None = None,
    voicing_conf_threshold: float = 0.35,
    ref_conf_threshold: float = 0.50,
    vel_clamp_st: float = 2.0,
    acc_clamp_st: float = 2.0,
    ref_delta_scale_st: float = 3.0,
    ref_dropout: bool = False,
    ref_log_rms_norm: torch.Tensor | None = None,
    ref_sibilant_prob: torch.Tensor | None = None,
    feature_dim: int = FEATURE_DIM,
) -> torch.Tensor:
    """Build canonical 36-dim (v1.1) or 40-dim (v1.2) float32 feature tensor [T, D] at 100 Hz.

    Channel layout:
      [0]      norm_midi = (raw_midi - 60.0) / 12.0 if voiced else 0.0
      [1]      register_rel = (raw_midi - singer_p75_midi) / 12.0 if voiced else 0.0
      [2]      voiced_mask (1.0 if f0_hz > 0 and conf >= 0.35 else 0.0)
      [3]      fcpe_conf clamped [0.0, 1.0]
      [4]      vel_st = diff1 on contiguous voiced frames, clamped [-2.0, 2.0]
      [5]      acc_st = diff2 of vel_st on contiguous voiced frames, clamped [-2.0, 2.0]
      [6..7]   sin(2*pi*raw_midi), cos(2*pi*raw_midi) if voiced else 0.0
      [8]      log_rms_norm clamped [-1.0, 1.0]
      [9]      sibilant_prob clamped [0.0, 1.0]
      [10..21] bgm_chroma_12d (zeros if absent)
      [22..33] pitch-relative transposition-equivariant chroma affinity
      [34]     ref_delta_norm = clamp((octave_folded_ref - raw_midi) / 3.0, -1, 1)
      [35]     ref_conf clamped [0.0, 1.0]
    Additional v1.2 gate-free continuous channels when `feature_dim == 40` (no 0.50 cutoff):
      [36]     ref_log_rms_norm clamped [-1.0, 1.0]
      [37]     ref_sibilant_prob clamped [0.0, 1.0]
      [38]     ref_vel_st = contiguous diff1 of ref_midi clamped [-2.0, 2.0]
      [39]     ref_chroma_affinity against L1-normalized bgm_chroma_12d in [0.0, 1.0]
    """
    eff_dim = FEATURE_DIM_V12 if int(feature_dim) == FEATURE_DIM_V12 else FEATURE_DIM
    f0 = torch.nan_to_num(f0_hz.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    conf = torch.nan_to_num(fcpe_conf.to(torch.float32), nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0)
    t = f0.shape[0]
    device = f0.device

    raw_midi = hz_to_midi(f0)
    voiced = (f0 > 0.0) & (conf >= voicing_conf_threshold)
    voiced_f = voiced.to(torch.float32)

    if singer_p75_midi is None:
        if voiced.any():
            singer_p75_midi = float(torch.quantile(raw_midi[voiced], 0.75).item())
        else:
            singer_p75_midi = 60.0

    feats = torch.zeros((t, eff_dim), dtype=torch.float32, device=device)

    # [0] norm_midi
    feats[:, IDX_NORM_MIDI] = torch.where(voiced, (raw_midi - 60.0) / 12.0, torch.zeros_like(raw_midi))
    # [1] register_rel
    feats[:, IDX_REGISTER_REL] = torch.where(
        voiced, (raw_midi - float(singer_p75_midi)) / 12.0, torch.zeros_like(raw_midi)
    )
    # [2] voiced_mask
    feats[:, IDX_VOICED_MASK] = voiced_f
    # [3] fcpe_conf
    feats[:, IDX_FCPE_CONF] = conf

    # [4] vel_st and [5] acc_st on contiguous voiced frames
    vel = torch.zeros_like(raw_midi)
    acc = torch.zeros_like(raw_midi)
    if t >= 2:
        contig1 = voiced[1:] & voiced[:-1]
        vel[1:] = torch.where(
            contig1,
            (raw_midi[1:] - raw_midi[:-1]).clamp(-vel_clamp_st, vel_clamp_st),
            torch.zeros(t - 1, dtype=torch.float32, device=device),
        )
    if t >= 3:
        contig2 = voiced[2:] & voiced[1:-1] & voiced[:-2]
        acc[2:] = torch.where(
            contig2,
            (vel[2:] - vel[1:-1]).clamp(-acc_clamp_st, acc_clamp_st),
            torch.zeros(t - 2, dtype=torch.float32, device=device),
        )
    feats[:, IDX_VEL_ST] = vel
    feats[:, IDX_ACC_ST] = acc

    # [6..7] sin/cos(2*pi*raw_midi)
    angle = 2.0 * math.pi * raw_midi
    feats[:, IDX_SIN_MIDI] = torch.where(voiced, torch.sin(angle), torch.zeros_like(raw_midi))
    feats[:, IDX_COS_MIDI] = torch.where(voiced, torch.cos(angle), torch.zeros_like(raw_midi))

    # [8] log_rms_norm
    if log_rms_norm is not None:
        feats[:, IDX_LOG_RMS_NORM] = torch.nan_to_num(
            _align_1d(log_rms_norm.to(torch.float32).to(device), t), nan=0.0
        ).clamp(-1.0, 1.0)
    # [9] sibilant_prob
    if sibilant_prob is not None:
        feats[:, IDX_SIBILANT_PROB] = torch.nan_to_num(
            _align_1d(sibilant_prob.to(torch.float32).to(device), t), nan=0.0
        ).clamp(0.0, 1.0)

    # [10..21] bgm_chroma_12d
    if bgm_chroma_12d is not None:
        c = torch.nan_to_num(bgm_chroma_12d.to(torch.float32).to(device), nan=0.0)
        if c.shape[0] > t:
            c = c[:t]
        elif c.shape[0] < t:
            c = F.pad(c, (0, 0, 0, t - c.shape[0]))
        feats[:, IDX_CHROMA_START:IDX_CHROMA_END] = c

    # [22..33] pitch-relative transposition-equivariant chroma affinity
    feats[:, IDX_REL_CHROMA_START:IDX_REL_CHROMA_END] = compute_relative_chroma(
        raw_midi=raw_midi,
        bgm_chroma_12d=feats[:, IDX_CHROMA_START:IDX_CHROMA_END],
        voiced_mask=voiced_f,
    )

    # [34..35] (v1.1) or [34..40] (v1.2 gate-free continuous reference observables)
    if not ref_dropout and ref_f0_hz is not None and ref_conf is not None:
        rf0 = torch.nan_to_num(_align_1d(ref_f0_hz.to(torch.float32).to(device), t), nan=0.0)
        rc = torch.nan_to_num(_align_1d(ref_conf.to(torch.float32).to(device), t), nan=0.0).clamp(0.0, 1.0)
        ref_midi = hz_to_midi(rf0)
        if eff_dim == FEATURE_DIM_V12:
            ref_has = (rf0 > 0.0) & (ref_midi > 0.0)
            both_voiced = voiced & ref_has
            folded = octave_fold_ref(ref_midi, raw_midi)
            ref_delta = ((folded - raw_midi) / float(ref_delta_scale_st)).clamp(-1.0, 1.0)
            feats[:, IDX_REF_DELTA_NORM] = torch.where(both_voiced, ref_delta, torch.zeros_like(ref_delta))
            feats[:, IDX_REF_CONF] = torch.where(ref_has, rc, torch.zeros_like(rc))

            if ref_log_rms_norm is not None:
                r_rms = torch.nan_to_num(
                    _align_1d(ref_log_rms_norm.to(torch.float32).to(device), t), nan=0.0
                ).clamp(-1.0, 1.0)
                feats[:, IDX_REF_LOG_RMS_NORM] = torch.where(ref_has, r_rms, torch.zeros_like(r_rms))
            if ref_sibilant_prob is not None:
                r_sib = torch.nan_to_num(
                    _align_1d(ref_sibilant_prob.to(torch.float32).to(device), t), nan=0.0
                ).clamp(0.0, 1.0)
                feats[:, IDX_REF_SIB_PROB] = torch.where(ref_has, r_sib, torch.zeros_like(r_sib))

            r_vel = torch.zeros_like(ref_midi)
            if t >= 2:
                r_contig = ref_has[1:] & ref_has[:-1]
                r_vel[1:] = torch.where(
                    r_contig,
                    (ref_midi[1:] - ref_midi[:-1]).clamp(-vel_clamp_st, vel_clamp_st),
                    torch.zeros(t - 1, dtype=torch.float32, device=device),
                )
            feats[:, IDX_REF_VEL_ST] = r_vel

            chroma_pos = feats[:, IDX_CHROMA_START:IDX_CHROMA_END].to(torch.float64).clamp_min(0.0)
            c_sum = chroma_pos.sum(dim=-1, keepdim=True)
            has_chroma = c_sum.squeeze(-1) > 1e-6
            chroma_l1 = chroma_pos / c_sum.clamp_min(1e-6)
            q = torch.remainder(ref_midi.to(torch.float64), 12.0)
            i0 = torch.floor(q).long() % 12
            i1 = (i0 + 1) % 12
            frac = q - torch.floor(q)
            c0 = torch.gather(chroma_l1, dim=-1, index=i0.unsqueeze(-1)).squeeze(-1)
            c1 = torch.gather(chroma_l1, dim=-1, index=i1.unsqueeze(-1)).squeeze(-1)
            aff = ((1.0 - frac) * c0 + frac * c1).clamp(0.0, 1.0).to(torch.float32)
            feats[:, IDX_REF_CHROMA_AFFINITY] = torch.where(
                ref_has & has_chroma, aff, torch.zeros_like(aff)
            )
        else:
            both_voiced = voiced & (rf0 > 0.0) & (rc >= ref_conf_threshold)
            folded = octave_fold_ref(ref_midi, raw_midi)
            ref_delta = ((folded - raw_midi) / float(ref_delta_scale_st)).clamp(-1.0, 1.0)
            feats[:, IDX_REF_DELTA_NORM] = torch.where(both_voiced, ref_delta, torch.zeros_like(ref_delta))
            feats[:, IDX_REF_CONF] = torch.where(rc >= ref_conf_threshold, rc, torch.zeros_like(rc))

    return torch.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
