"""Pure-PyTorch 48 kHz log-frequency 12-D chroma & score-MIDI chord chroma synthesizer."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# Major, minor, and neutral triad pitch-class templates (offsets from root)
_MAJOR_INTERVALS = (0, 4, 7)
_MINOR_INTERVALS = (0, 3, 7)
_MAJOR_KEY_PCS = (0, 2, 4, 5, 7, 9, 11)
_MINOR_KEY_PCS = (0, 2, 3, 5, 7, 8, 10)


def extract_chroma_12d(
    waveform: torch.Tensor,
    sample_rate: int = 48000,
    hop_length: int = 480,
    n_fft: int = 4096,
    n_frames: int | None = None,
    f_min: float = 65.40639132514966,   # C2
    f_max: float = 4186.009044809578,   # C8
    eps: float = 1e-8,
) -> torch.Tensor:
    """Compute L2-normalized 12-D pitch-class chroma [C, C#, ..., B] at 100 Hz.

    Args:
        waveform: 1-D [N] or 2-D [C, N] float tensor.
        sample_rate: Input sample rate (default 48000 Hz).
        hop_length: Hop size in samples (default 480 -> 100 Hz).
        n_fft: FFT window size for log-frequency pitch mapping.
        n_frames: Optional exact target frame count (pads/crops end).
        f_min: Minimum frequency mapped to chroma bins.
        f_max: Maximum frequency mapped to chroma bins.

    Returns:
        chroma: Float32 tensor of shape [T, 12], L2-normalized per frame.
    """
    if waveform.ndim == 2:
        mono = waveform.mean(dim=0)
    elif waveform.ndim == 1:
        mono = waveform
    else:
        raise ValueError(f"Expected 1-D or 2-D waveform, got shape {tuple(waveform.shape)}")

    mono = torch.nan_to_num(mono.to(torch.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if mono.numel() == 0:
        t = n_frames if n_frames is not None else 0
        return torch.zeros((t, 12), dtype=torch.float32, device=waveform.device)

    pad = n_fft // 2
    if mono.numel() < pad + 1:
        mono = F.pad(mono, (0, pad + 1 - mono.numel()))
    window = torch.hann_window(n_fft, dtype=torch.float32, device=mono.device)
    spec = torch.stft(
        mono,
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )
    mag = spec.abs()  # [F, T]
    n_freqs = mag.shape[0]

    freqs = torch.fft.rfftfreq(n_fft, d=1.0 / float(sample_rate)).to(mono.device)
    valid = (freqs >= f_min) & (freqs <= f_max)
    valid_freqs = freqs[valid]

    # Map valid FFT bins smoothly to 12 pitch classes via raised-cosine soft assignment.
    midi_bins = 69.0 + 12.0 * torch.log2(valid_freqs / 440.0)
    pc_float = torch.remainder(midi_bins, 12.0)  # [Fv]
    pcs = torch.arange(12, dtype=torch.float32, device=mono.device).unsqueeze(1)  # [12, 1]
    dist = torch.remainder(pc_float.unsqueeze(0) - pcs + 6.0, 12.0) - 6.0  # [-6, 6)
    # Gaussian weighting with sigma ~0.35 semitones keeps chroma sharp yet smooth
    filterbank = torch.exp(-0.5 * (dist / 0.35) ** 2)  # [12, Fv]
    # Apply gentle low/high rolloff by log-distance from vocal core
    fb_full = torch.zeros((12, n_freqs), dtype=torch.float32, device=mono.device)
    fb_full[:, valid] = filterbank

    chroma_ft = torch.matmul(fb_full, mag)  # [12, T]
    chroma = chroma_ft.transpose(0, 1)  # [T, 12]

    # L2 normalize per frame; near-silent frames stay zero.
    norms = torch.linalg.vector_norm(chroma, dim=-1, keepdim=True)
    chroma = torch.where(norms > eps, chroma / norms.clamp_min(eps), torch.zeros_like(chroma))

    if n_frames is not None:
        if chroma.shape[0] > n_frames:
            chroma = chroma[:n_frames]
        elif chroma.shape[0] < n_frames:
            pad_t = n_frames - chroma.shape[0]
            chroma = F.pad(chroma, (0, 0, 0, pad_t))

    return torch.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)


def synthesize_chord_chroma_from_midi(
    target_midi: torch.Tensor,
    voiced_mask: torch.Tensor | None = None,
    key_root_pc: int | None = None,
    is_minor: bool = False,
    window_frames: int = 100,
    chord_weight: float = 0.70,
    key_weight: float = 0.25,
    melody_weight: float = 0.35,
    smooth_frames: int = 25,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Synthesize key-consistent, score-aligned 12-D harmonic chord chroma from target MIDI.

    Never produces random wrong-key BGM: detects the dominant major/minor key if
    `key_root_pc` is not supplied, fits a diatonic triad over sliding windows, and
    returns smooth L2-normalized chroma [T, 12].
    """
    t = target_midi.shape[0]
    device = target_midi.device
    if t == 0:
        return torch.zeros((0, 12), dtype=torch.float32, device=device)

    midi = target_midi.to(torch.float32)
    if voiced_mask is None:
        mask = (midi > 0.0) & torch.isfinite(midi)
    else:
        mask = (voiced_mask > 0.5) & (midi > 0.0) & torch.isfinite(midi)

    # Global pitch-class histogram for key estimation.
    pc_hist = torch.zeros(12, dtype=torch.float32, device=device)
    if mask.any():
        pcs = torch.remainder(torch.round(midi[mask]).long(), 12)
        pc_hist.scatter_add_(0, pcs, torch.ones_like(pcs, dtype=torch.float32))

    if key_root_pc is None:
        best_score = -1.0
        best_root = 0
        best_minor = False
        if pc_hist.sum() > 0:
            maj_mask = torch.zeros(12, dtype=torch.float32, device=device)
            min_mask = torch.zeros(12, dtype=torch.float32, device=device)
            for p in _MAJOR_KEY_PCS:
                maj_mask[p] = 1.0
            for p in _MINOR_KEY_PCS:
                min_mask[p] = 1.0
            # Weight tonic/dominant slightly higher
            maj_mask[0] = 1.5
            maj_mask[7] = 1.25
            min_mask[0] = 1.5
            min_mask[7] = 1.25
            for r in range(12):
                s_maj = float((pc_hist * torch.roll(maj_mask, r)).sum().item())
                s_min = float((pc_hist * torch.roll(min_mask, r)).sum().item())
                if s_maj > best_score:
                    best_score, best_root, best_minor = s_maj, r, False
                if s_min > best_score:
                    best_score, best_root, best_minor = s_min, r, True
        key_root_pc = best_root
        is_minor = best_minor

    # Build diatonic scale template.
    key_pcs = _MINOR_KEY_PCS if is_minor else _MAJOR_KEY_PCS
    scale_vec = torch.zeros(12, dtype=torch.float32, device=device)
    for interval in key_pcs:
        scale_vec[(key_root_pc + interval) % 12] = 1.0

    # Build diatonic triad candidate bank [7, 12]
    triads = []
    for idx in range(7):
        root = (key_root_pc + key_pcs[idx]) % 12
        third = (key_root_pc + key_pcs[(idx + 2) % 7]) % 12
        fifth = (key_root_pc + key_pcs[(idx + 4) % 7]) % 12
        vec = torch.zeros(12, dtype=torch.float32, device=device)
        vec[root] = 1.0
        vec[third] = 0.85
        vec[fifth] = 0.90
        triads.append(vec)
    triad_bank = torch.stack(triads, dim=0)  # [7, 12]

    # Per-frame melody pitch-class distribution (soft one-hot).
    mel_pc = torch.zeros((t, 12), dtype=torch.float32, device=device)
    if mask.any():
        valid_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        valid_pcs = torch.remainder(midi[valid_idx], 12.0)
        bins = torch.arange(12, dtype=torch.float32, device=device).unsqueeze(0)
        d = torch.remainder(valid_pcs.unsqueeze(1) - bins + 6.0, 12.0) - 6.0
        mel_pc[valid_idx] = torch.exp(-0.5 * (d / 0.4) ** 2)

    # Fit best diatonic triad in each non-overlapping window and fill frames.
    chroma = torch.zeros((t, 12), dtype=torch.float32, device=device)
    step = max(1, int(window_frames))
    for start in range(0, t, step):
        end = min(t, start + step)
        win_sum = mel_pc[start:end].sum(dim=0)  # [12]
        if float(win_sum.sum().item()) > eps:
            scores = torch.matmul(triad_bank, win_sum)
            best_idx = int(torch.argmax(scores).item())
            chord_vec = triad_bank[best_idx]
        else:
            # Default to tonic triad for unvoiced gaps so key context persists.
            chord_vec = triad_bank[0]
        chroma[start:end] = (
            chord_weight * chord_vec.unsqueeze(0)
            + key_weight * scale_vec.unsqueeze(0)
            + melody_weight * mel_pc[start:end]
        )

    # Temporal smoothing with reflected box/Gaussian kernel for realistic harmonic transitions.
    if smooth_frames > 1 and t >= 3:
        k = min(smooth_frames | 1, t if t % 2 == 1 else t - 1)
        if k >= 3:
            half = k // 2
            x = torch.linspace(-2.0, 2.0, k, dtype=torch.float32, device=device)
            kernel = torch.exp(-0.5 * x ** 2)
            kernel = (kernel / kernel.sum()).view(1, 1, k).repeat(12, 1, 1)
            c_in = chroma.transpose(0, 1).unsqueeze(0)  # [1, 12, T]
            c_pad = F.pad(c_in, (half, half), mode="replicate")
            chroma = F.conv1d(c_pad, kernel, groups=12).squeeze(0).transpose(0, 1)

    norms = torch.linalg.vector_norm(chroma, dim=-1, keepdim=True)
    chroma = torch.where(norms > eps, chroma / norms.clamp_min(eps), torch.zeros_like(chroma))
    return torch.nan_to_num(chroma, nan=0.0, posinf=0.0, neginf=0.0)


def transpose_chroma_12d(chroma: torch.Tensor, semitones: float) -> torch.Tensor:
    """Continuously shift 12-D chroma along the pitch-class circle by `semitones`.

    Positive `semitones` shifts pitch class `p` to `(p + semitones) mod 12`.
    """
    n_bins = chroma.shape[-1]
    assert n_bins == 12, f"Expected 12 chroma bins, got {n_bins}"
    idx = torch.remainder(
        torch.arange(12, dtype=chroma.dtype, device=chroma.device) - float(semitones),
        12.0,
    )
    i0 = torch.floor(idx).long() % 12
    i1 = (i0 + 1) % 12
    frac = (idx - torch.floor(idx)).to(chroma.dtype)
    # Broadcast over leading dimensions
    shape = (1,) * (chroma.ndim - 1) + (12,)
    frac = frac.view(shape)
    return (1.0 - frac) * chroma.index_select(-1, i0) + frac * chroma.index_select(-1, i1)


def chord_alignment_targets(chroma: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """Convert raw chroma [..., 12] into a normalized pitch-class distribution for loss."""
    c = chroma.clamp_min(0.0)
    s = c.sum(dim=-1, keepdim=True)
    return torch.where(s > eps, c / s.clamp_min(eps), torch.full_like(c, 1.0 / 12.0))


def is_valid_chroma(chroma: torch.Tensor) -> bool:
    return (
        chroma.ndim == 2
        and chroma.shape[1] == 12
        and bool(torch.isfinite(chroma).all().item())
    )
