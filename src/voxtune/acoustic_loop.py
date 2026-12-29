"""Layer 3 De-Sim: 48 kHz time-varying pitch warp + RIR + bleed + FCPE observation loop."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F


def warp_waveform_pitch_timevarying(
    waveform: torch.Tensor,
    cents_curve_100hz: torch.Tensor,
    sample_rate: int = 48000,
    hop_length: int = 480,
) -> torch.Tensor:
    """Apply a smooth, phase-coherent time-varying pitch warp to a 48 kHz waveform.

    Uses a pure-PyTorch phase-coherent STFT vocoder: estimates each bin's true
    instantaneous frequency from frame-to-frame phase differences, multiplies
    frequencies by `2^(cents(t)/1200)` (via bin interpolation + phase accumulation),
    and reconstructs with ISTFT to preserve exact length `N` and harmonic coherence.

    Args:
        waveform: [N] float32 mono waveform.
        cents_curve_100hz: [T] float32 pitch shift curve in cents at 100 Hz.
        sample_rate: Sample rate (default 48000 Hz).
        hop_length: Hop length matching 100 Hz frame rate (default 480).

    Returns:
        warped: [N] float32 mono waveform of identical length.
    """
    x = waveform.to(torch.float32)
    if x.ndim == 2:
        x = x.mean(dim=0)
    n = x.shape[0]
    if n == 0 or cents_curve_100hz.numel() == 0:
        return x.clone()

    device = x.device
    n_fft = 2048
    hop = hop_length  # 480 samples = 10 ms @ 48 kHz
    win = torch.hann_window(n_fft, dtype=torch.float32, device=device)

    spec = torch.stft(
        x,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        pad_mode="reflect",
        return_complex=True,
    )  # [F, T_stft]
    n_freq, t_stft = spec.shape
    mag = spec.abs()
    phase = torch.angle(spec)

    # Align cents curve to STFT frame count.
    c = cents_curve_100hz.to(torch.float32).to(device).view(1, 1, -1)
    c_frames = F.interpolate(c, size=t_stft, mode="linear", align_corners=False).view(-1)
    ratios = torch.pow(2.0, c_frames / 1200.0)  # [T_stft]

    # Compute true instantaneous frequency (radians / hop) per bin and frame.
    omega_bin = (2.0 * math.pi * hop / n_fft) * torch.arange(n_freq, dtype=torch.float32, device=device)
    dphi = torch.zeros_like(phase)
    if t_stft > 1:
        diff = phase[:, 1:] - phase[:, :-1] - omega_bin.unsqueeze(1)
        # Wrap to (-pi, pi]
        diff = diff - 2.0 * math.pi * torch.round(diff / (2.0 * math.pi))
        dphi[:, 1:] = omega_bin.unsqueeze(1) + diff
        dphi[:, 0] = omega_bin
    else:
        dphi[:, 0] = omega_bin

    # Shift magnitude and instantaneous frequency continuously along the frequency axis.
    bins = torch.arange(n_freq, dtype=torch.float32, device=device)  # [F]
    src_bins = bins.unsqueeze(1) / ratios.unsqueeze(0)  # [F, T_stft]
    i0 = torch.floor(src_bins).long()
    i1 = i0 + 1
    frac = src_bins - i0.to(torch.float32)

    valid0 = (i0 >= 0) & (i0 < n_freq)
    valid1 = (i1 >= 0) & (i1 < n_freq)
    i0c = i0.clamp(0, n_freq - 1)
    i1c = i1.clamp(0, n_freq - 1)

    m0 = torch.gather(mag, 0, i0c) * valid0.to(torch.float32)
    m1 = torch.gather(mag, 0, i1c) * valid1.to(torch.float32)
    out_mag = (1.0 - frac) * m0 + frac * m1

    f0 = torch.gather(dphi, 0, i0c) * valid0.to(torch.float32)
    f1 = torch.gather(dphi, 0, i1c) * valid1.to(torch.float32)
    # Pick dominant neighbor's instantaneous frequency to avoid phase cancellation.
    use_0 = (m0 >= m1)
    out_dphi = torch.where(use_0, f0, f1) * ratios.unsqueeze(0)

    # Accumulate synthesis phase across time.
    out_phase = torch.zeros_like(phase)
    out_phase[:, 0] = phase[:, 0]
    if t_stft > 1:
        out_phase[:, 1:] = phase[:, 0:1] + torch.cumsum(out_dphi[:, 1:], dim=1)

    out_spec = torch.polar(out_mag, out_phase)
    warped = torch.istft(
        out_spec,
        n_fft=n_fft,
        hop_length=hop,
        win_length=n_fft,
        window=win,
        center=True,
        length=n,
    )
    return torch.nan_to_num(warped, nan=0.0, posinf=0.0, neginf=0.0)


def synthesize_rir(
    sample_rate: int = 48000,
    rt60_s: float = 0.25,
    pre_delay_ms: float = 8.0,
    seed: int = 0,
) -> torch.Tensor:
    """Generate a lightweight synthetic room impulse response (direct + early + tail)."""
    gen = torch.Generator().manual_seed(int(seed))
    ir_len = max(256, int(sample_rate * min(max(rt60_s, 0.05), 0.8)))
    ir = torch.zeros(ir_len, dtype=torch.float32)
    ir[0] = 1.0

    # Early reflections (5-40 ms)
    for delay_ms, gain in ((7.0, 0.22), (13.0, 0.17), (21.0, 0.12), (33.0, 0.08)):
        idx = int(round((delay_ms + pre_delay_ms * 0.5) * sample_rate / 1000.0))
        if 1 <= idx < ir_len:
            ir[idx] += gain * (1.0 if int(torch.randint(0, 2, (1,), generator=gen)) == 0 else -1.0)

    # Exponentially decaying diffuse tail
    pre_idx = min(ir_len - 1, int(round(pre_delay_ms * sample_rate / 1000.0)))
    t = torch.arange(ir_len - pre_idx, dtype=torch.float32) / float(sample_rate)
    decay = torch.exp(-6.9078 * t / max(rt60_s, 0.05))
    noise = torch.randn(ir_len - pre_idx, generator=gen, dtype=torch.float32)
    ir[pre_idx:] += 0.18 * decay * noise

    # Energy normalize while keeping direct sound prominent
    norm = torch.linalg.vector_norm(ir).clamp_min(1e-6)
    return ir / norm


def apply_rir_and_bleed(
    vocal: torch.Tensor,
    bgm: torch.Tensor | None = None,
    rir: torch.Tensor | None = None,
    wet_mix: float = 0.12,
    bleed_snr_db: float = 28.0,
    noise_snr_db: float = 42.0,
    seed: int = 0,
) -> torch.Tensor:
    """Apply optional room reverb, headphone BGM bleed, and gentle mic noise."""
    x = vocal.to(torch.float32)
    if x.ndim == 2:
        x = x.mean(dim=0)
    n = x.shape[0]
    if n == 0:
        return x.clone()

    if rir is not None and wet_mix > 0.0:
        k = rir.to(device=x.device, dtype=torch.float32).view(1, 1, -1)
        conv = F.conv1d(x.view(1, 1, -1), k.flip(-1), padding=k.shape[-1] - 1).view(-1)[:n]
        x = (1.0 - wet_mix) * x + wet_mix * conv

    rms_vox = torch.sqrt((x ** 2).mean().clamp_min(1e-10))

    if bgm is not None and bleed_snr_db < 80.0:
        b = bgm.to(device=x.device, dtype=torch.float32)
        if b.ndim == 2:
            b = b.mean(dim=0)
        if b.shape[0] < n:
            b = F.pad(b, (0, n - b.shape[0]))
        else:
            b = b[:n]
        rms_bgm = torch.sqrt((b ** 2).mean().clamp_min(1e-10))
        gain = (rms_vox / rms_bgm) * (10.0 ** (-bleed_snr_db / 20.0))
        x = x + gain * b

    if noise_snr_db < 80.0:
        gen = torch.Generator(device=x.device).manual_seed(int(seed) + 17)
        noise = torch.randn(n, generator=gen, dtype=torch.float32, device=x.device)
        gain_n = rms_vox * (10.0 ** (-noise_snr_db / 20.0))
        x = x + gain_n * noise

    peak = x.abs().max().clamp_min(1.0)
    return torch.nan_to_num(x / peak, nan=0.0, posinf=0.0, neginf=0.0)


def decode_fcpe_probs(
    probs: torch.Tensor,
    cent_table: torch.Tensor,
    threshold: float = 0.006,
    f0_min: float = 55.0,
    f0_max: float = 1760.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact 9-bin local-argmax FCPE decoder returning `(f0_hz, continuous_peak_conf)`."""
    b, t, d = probs.shape
    ci = cent_table[None, None, :].to(device=probs.device, dtype=probs.dtype).expand(b, t, d)
    conf, idx = torch.max(probs, dim=-1, keepdim=True)  # [B, T, 1]
    offsets = torch.arange(-4, 5, device=probs.device, dtype=torch.long)
    loc_idx = (idx + offsets).clamp(0, d - 1)
    ci_l = torch.gather(ci, -1, loc_idx)
    p_l = torch.gather(probs, -1, loc_idx)
    cents = (ci_l * p_l).sum(dim=-1) / p_l.sum(dim=-1).clamp_min(1e-12)
    f0_hz = 10.0 * torch.pow(2.0, cents / 1200.0)
    conf_2d = conf.squeeze(-1).clamp(0.0, 1.0)
    valid = (conf_2d > float(threshold)) & (f0_hz >= float(f0_min)) & (f0_hz <= float(f0_max))
    f0_out = torch.where(valid, f0_hz, torch.zeros_like(f0_hz))
    return f0_out.to(torch.float32), conf_2d.to(torch.float32)


class WaveformPitchCorruptor:
    """Layer 3 acoustic observation loop: warp 48 kHz vocal, add RIR/bleed, re-track F0."""

    def __init__(
        self,
        sample_rate: int = 48000,
        hop_length: int = 480,
        use_fcpe: bool = False,
        device: str | None = None,
        fcpe_threshold: float = 0.006,
        f0_min: float = 55.0,
        f0_max: float = 1760.0,
    ) -> None:
        self.sample_rate = sample_rate
        self.hop_length = hop_length
        self.use_fcpe = use_fcpe
        if device is None:
            self.device = "cuda" if (use_fcpe and torch.cuda.is_available()) else "cpu"
        else:
            self.device = device
        self.fcpe_threshold = float(fcpe_threshold)
        self.f0_min = float(f0_min)
        self.f0_max = float(f0_max)
        self._fcpe_model = None
        self._resampler_16k = None

    def _get_fcpe(self):
        if self._fcpe_model is None:
            import torchfcpe  # lazy import so CPU tests stay fast/offline

            self._fcpe_model = torchfcpe.spawn_bundled_infer_model(device=self.device)
        return self._fcpe_model

    def _get_resampler_16k(self):
        if self._resampler_16k is None:
            import torchaudio

            self._resampler_16k = torchaudio.transforms.Resample(
                orig_freq=self.sample_rate, new_freq=16000
            ).to(self.device)
        return self._resampler_16k

    @torch.no_grad()
    def track_f0_batch(
        self, waveforms_48k: torch.Tensor, target_frames: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Batched F0 & continuous peak-confidence tracking at 100 Hz.

        Args:
            waveforms_48k: `[B, N]` (or `[N]`) float32 mono waveform(s).
            target_frames: Exact desired output frame count `T`.

        Returns:
            `(f0_hz_cpu [B, T], conf_cpu [B, T])` float32 tensors on CPU.
        """
        wavs = waveforms_48k.to(torch.float32)
        if wavs.ndim == 1:
            wavs = wavs.unsqueeze(0)
        elif wavs.ndim == 3:
            wavs = wavs.mean(dim=1)
        bsz = wavs.shape[0]
        if target_frames <= 0 or bsz == 0:
            return (
                torch.zeros((bsz, max(0, target_frames)), dtype=torch.float32),
                torch.zeros((bsz, max(0, target_frames)), dtype=torch.float32),
            )

        if self.use_fcpe:
            bundled = self._get_fcpe()
            wav_dev = wavs.to(self.device, non_blocking=True)
            if self.sample_rate != 16000:
                wav_16k = self._get_resampler_16k()(wav_dev)
            else:
                wav_16k = wav_dev
            mel = bundled.wav2mel(wav_16k.unsqueeze(-1), sample_rate=16000)
            probs = bundled.model(mel)
            f0_b, conf_b = decode_fcpe_probs(
                probs,
                bundled.model.cent_table,
                threshold=self.fcpe_threshold,
                f0_min=self.f0_min,
                f0_max=self.f0_max,
            )
            if f0_b.shape[1] != target_frames:
                f0_b = F.interpolate(
                    f0_b.unsqueeze(1), size=target_frames, mode="nearest"
                ).squeeze(1)
                conf_b = F.interpolate(
                    conf_b.unsqueeze(1), size=target_frames, mode="linear", align_corners=False
                ).squeeze(1)
            return f0_b.detach().cpu(), conf_b.detach().cpu()

        f0_list = []
        conf_list = []
        for i in range(bsz):
            f_i, c_i = _autocorr_f0_100hz(
                wavs[i], self.sample_rate, self.hop_length, target_frames
            )
            f0_list.append(f_i)
            conf_list.append(c_i)
        return torch.stack(f0_list, dim=0), torch.stack(conf_list, dim=0)

    def track_f0(
        self, waveform: torch.Tensor, target_frames: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Re-track F0 and continuous peak confidence at 100 Hz for one waveform."""
        f0_b, conf_b = self.track_f0_batch(waveform, target_frames)
        return f0_b[0], conf_b[0]

    def corrupt_and_observe(
        self,
        vocal_48k: torch.Tensor,
        cents_curve_100hz: torch.Tensor,
        bgm_48k: torch.Tensor | None = None,
        wet_mix: float = 0.08,
        bleed_snr_db: float = 30.0,
        noise_snr_db: float = 45.0,
        rt60_s: float = 0.22,
        seed: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(corrupted_wav_48k_cpu, observed_f0_hz_cpu, observed_conf_cpu)`."""
        dev = torch.device(self.device)
        vox = vocal_48k.to(device=dev, dtype=torch.float32)
        curve = cents_curve_100hz.to(device=dev, dtype=torch.float32)
        bgm_dev = bgm_48k.to(device=dev, dtype=torch.float32) if bgm_48k is not None else None

        warped = warp_waveform_pitch_timevarying(
            vox, curve, self.sample_rate, self.hop_length
        )
        rir = (
            synthesize_rir(self.sample_rate, rt60_s=rt60_s, seed=seed).to(dev)
            if wet_mix > 0
            else None
        )
        degraded = apply_rir_and_bleed(
            warped,
            bgm=bgm_dev,
            rir=rir,
            wet_mix=wet_mix,
            bleed_snr_db=bleed_snr_db,
            noise_snr_db=noise_snr_db,
            seed=seed,
        )
        target_frames = int(cents_curve_100hz.shape[0])
        f0_obs, conf_obs = self.track_f0(degraded, target_frames)
        return degraded.detach().cpu(), f0_obs, conf_obs


def _autocorr_f0_100hz(
    waveform: torch.Tensor,
    sample_rate: int,
    hop_length: int,
    target_frames: int,
    f_min: float = 65.0,
    f_max: float = 1200.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic zero-network autocorrelation pitch tracker for offline/unit testing."""
    x = waveform.detach().cpu().numpy().astype(np.float32)
    win_len = min(len(x), hop_length * 4)
    min_lag = max(1, int(sample_rate / f_max))
    max_lag = max(min_lag + 2, int(sample_rate / f_min))
    f0 = np.zeros(target_frames, dtype=np.float32)
    conf = np.zeros(target_frames, dtype=np.float32)
    if win_len < max_lag + 2:
        return torch.from_numpy(f0), torch.from_numpy(conf)

    x_pad = np.pad(x, (win_len // 2, win_len // 2))
    for t in range(target_frames):
        s = t * hop_length
        frame = x_pad[s : s + win_len]
        if frame.shape[0] < win_len:
            break
        energy = float(np.dot(frame, frame))
        if energy < 1e-6:
            continue
        frame_zm = frame - frame.mean()
        fft_len = 1 << int(math.ceil(math.log2(win_len * 2)))
        spec = np.fft.rfft(frame_zm, n=fft_len)
        ac = np.fft.irfft(spec * np.conj(spec), n=fft_len)[: max_lag + 1]
        if ac[0] <= 1e-8:
            continue
        ac /= ac[0]
        seg = ac[min_lag : max_lag + 1]
        best_rel = int(np.argmax(seg))
        peak = float(seg[best_rel])
        lag = min_lag + best_rel
        # Parabolic refinement
        if 0 < best_rel < seg.shape[0] - 1:
            y0, y1, y2 = float(seg[best_rel - 1]), peak, float(seg[best_rel + 1])
            denom = y0 - 2.0 * y1 + y2
            if abs(denom) > 1e-6:
                lag_refined = lag + 0.5 * (y0 - y2) / denom
            else:
                lag_refined = float(lag)
        else:
            lag_refined = float(lag)
        if peak >= 0.35 and lag_refined > 0:
            f0[t] = float(sample_rate / lag_refined)
            conf[t] = float(np.clip(peak, 0.0, 1.0))

    return torch.from_numpy(f0), torch.from_numpy(conf)
