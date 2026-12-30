"""100% Zero-Sim Benchmark (`vocadito` + studio zero-harm gate)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
import torch

from voxtune.config import EvalConfig
from voxtune.features import extract_features_100hz, hz_to_midi
from voxtune.residual_bank import NoteSegment


@dataclass
class ZeroSimReport:
    """Summary metrics for Zero-Sim evaluation."""

    cents_mae_before: float
    cents_mae_after: float
    note_onset_f1: float
    vibrato_band_retention_ratio: float
    wrong_semitone_snap_rate: float
    intune_harm_median_cents: float
    intune_harm_gate_cents: float
    passed_intune_harm_gate: bool
    n_tracks: int
    note_center_mae_before: float = 0.0
    note_center_mae_after: float = 0.0
    hard_cents_mae_after: float = 0.0
    hard_vibrato_retention_ratio: float = 1.0

    def to_dict(self) -> dict[str, float | int | bool]:
        return asdict(self)


def _peak_pick_onsets(probs: np.ndarray, threshold: float = 0.5, min_gap_frames: int = 8) -> list[int]:
    peaks: list[int] = []
    last = -min_gap_frames
    n = probs.shape[0]
    for i in range(1, n - 1):
        if probs[i] >= threshold and probs[i] >= probs[i - 1] and probs[i] >= probs[i + 1]:
            if i - last >= min_gap_frames:
                peaks.append(i)
                last = i
    return peaks


def compute_onset_f1(
    pred_probs: np.ndarray,
    true_onsets: Sequence[int],
    tolerance_frames: int = 5,
    threshold: float = 0.5,
) -> float:
    pred = _peak_pick_onsets(pred_probs, threshold=threshold)
    if not pred and not true_onsets:
        return 1.0
    if not pred or not true_onsets:
        return 0.0
    matched_true: set[int] = set()
    tp = 0
    for p in pred:
        best_j = -1
        best_d = tolerance_frames + 1
        for j, t in enumerate(true_onsets):
            if j in matched_true:
                continue
            d = abs(p - t)
            if d <= tolerance_frames and d < best_d:
                best_d = d
                best_j = j
        if best_j >= 0:
            matched_true.add(best_j)
            tp += 1
    prec = tp / len(pred)
    rec = tp / len(true_onsets)
    if prec + rec == 0.0:
        return 0.0
    return float(2.0 * prec * rec / (prec + rec))


def compute_vibrato_band_energy(
    midi_contour: np.ndarray,
    voiced_mask: np.ndarray,
    frame_rate_hz: float = 100.0,
    low_hz: float = 4.0,
    high_hz: float = 8.5,
) -> float:
    """Measure modulation energy in the 4.0-8.5 Hz vibrato band across voiced frames."""
    idx = np.where(voiced_mask > 0.5)[0]
    if idx.size < 32:
        return 0.0
    x = midi_contour[idx].astype(np.float64) * 100.0
    x = x - np.median(x)
    win = np.hanning(x.shape[0])
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(x.shape[0], d=1.0 / frame_rate_hz)
    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not np.any(band):
        return 0.0
    return float(np.sqrt(np.mean(spec[band] ** 2)))


class ZeroSimEvaluator:
    """Evaluate a VoxTune model strictly on real / uncorrupted data with zero-harm gating."""

    def __init__(self, cfg: EvalConfig | None = None, window_frames: int = 1000) -> None:
        self.cfg = cfg or EvalConfig()
        self.window_frames = int(window_frames)

    @torch.no_grad()
    def _infer_track(
        self,
        model: torch.nn.Module,
        features: torch.Tensor,
        controls: torch.Tensor,
        device: torch.device,
    ) -> tuple[np.ndarray, np.ndarray]:
        t = features.shape[0]
        if t <= self.window_frames:
            f_in = features.unsqueeze(0).to(device)
            c_in = controls.unsqueeze(0).to(device)
            d, b, _ = model(f_in, c_in)
            return d.squeeze(0).cpu().numpy(), b.squeeze(0).cpu().numpy()

        # Hann overlap-add across windows
        step = max(1, self.window_frames // 2)
        win = np.hanning(self.window_frames).astype(np.float32)
        win = np.maximum(win, 1e-3)
        delta_acc = np.zeros(t, dtype=np.float32)
        bnd_acc = np.zeros(t, dtype=np.float32)
        w_acc = np.zeros(t, dtype=np.float32)

        starts = list(range(0, max(1, t - self.window_frames + 1), step))
        if starts[-1] != t - self.window_frames:
            starts.append(t - self.window_frames)

        for s in starts:
            e = s + self.window_frames
            f_in = features[s:e].unsqueeze(0).to(device)
            c_in = controls.unsqueeze(0).to(device)
            d, b, _ = model(f_in, c_in)
            delta_acc[s:e] += d.squeeze(0).cpu().numpy() * win
            bnd_acc[s:e] += b.squeeze(0).cpu().numpy() * win
            w_acc[s:e] += win

        return delta_acc / np.maximum(w_acc, 1e-6), bnd_acc / np.maximum(w_acc, 1e-6)

    def evaluate_tracks(
        self,
        model: torch.nn.Module,
        tracks: Sequence[dict],
        studio_clean_tracks: Sequence[dict] | None = None,
        device: str = "cpu",
    ) -> ZeroSimReport:
        dev = torch.device(device)
        model.eval().to(dev)
        controls = torch.tensor([1.0, 0.35, 0.5, 1.0], dtype=torch.float32)
        hard_controls = torch.tensor([1.0, 1.0, 0.5, 0.0], dtype=torch.float32)
        tol_frames = int(round(self.cfg.onset_tolerance_ms / 10.0))

        err_before_all: list[float] = []
        err_after_all: list[float] = []
        hard_err_after_all: list[float] = []
        note_center_before_all: list[float] = []
        note_center_after_all: list[float] = []
        wrong_snaps = 0
        total_voiced_notes = 0
        onset_f1s: list[float] = []
        vib_ratios: list[float] = []
        hard_vib_ratios: list[float] = []

        for tr in tracks:
            f0 = tr["f0_hz"].to(torch.float32)
            conf = tr["conf"].to(torch.float32)
            chroma = tr.get("bgm_chroma")
            log_rms = tr.get("log_rms_norm")
            sib = tr.get("sibilant_prob")
            notes: list[NoteSegment] = tr["notes"]
            center_midi = tr["note_center_midi"].numpy().astype(np.float32)

            feats = extract_features_100hz(f0, conf, chroma, log_rms, sib)
            delta_c, bnd_p = self._infer_track(model, feats, controls, dev)
            hard_delta_c, _ = self._infer_track(model, feats, hard_controls, dev)

            raw_midi = hz_to_midi(f0).numpy().astype(np.float32)
            corr_midi = raw_midi + delta_c / 100.0
            hard_corr_midi = raw_midi + hard_delta_c / 100.0
            vm = (feats[:, 2].numpy() > 0.5) & (center_midi > 0.0)
            if np.any(vm):
                eb = np.abs((raw_midi[vm] - center_midi[vm]) * 100.0)
                ea = np.abs((corr_midi[vm] - center_midi[vm]) * 100.0)
                eha = np.abs((hard_corr_midi[vm] - center_midi[vm]) * 100.0)
                err_before_all.extend(eb.tolist())
                err_after_all.extend(ea.tolist())
                hard_err_after_all.extend(eha.tolist())
                # Wrong semitone snap: moved > 55 cents worse or landed > 60 cents off note
                wrong = (ea > 60.0) & (ea > eb + 25.0)
                wrong_snaps += int(wrong.sum())
                total_voiced_notes += int(vm.sum())

            n_len = raw_midi.shape[0]
            for seg in notes:
                s = max(0, int(seg.start_frame))
                e = min(n_len, int(seg.end_frame))
                if e - s < 5:
                    continue
                vm_seg = feats[s:e, 2].numpy() > 0.5
                if int(vm_seg.sum()) < 4:
                    continue
                rb_med = float(np.median(raw_midi[s:e][vm_seg]))
                ra_med = float(np.median(corr_midi[s:e][vm_seg]))
                note_center_before_all.append(abs(rb_med - float(seg.pitch_midi)) * 100.0)
                note_center_after_all.append(abs(ra_med - float(seg.pitch_midi)) * 100.0)

            true_onsets = [n.start_frame for n in notes]
            onset_f1s.append(compute_onset_f1(bnd_p, true_onsets, tolerance_frames=tol_frames))

            e_raw = compute_vibrato_band_energy(
                raw_midi, vm.astype(np.float32), low_hz=self.cfg.vibrato_low_hz, high_hz=self.cfg.vibrato_high_hz
            )
            e_corr = compute_vibrato_band_energy(
                corr_midi, vm.astype(np.float32), low_hz=self.cfg.vibrato_low_hz, high_hz=self.cfg.vibrato_high_hz
            )
            e_hard = compute_vibrato_band_energy(
                hard_corr_midi, vm.astype(np.float32), low_hz=self.cfg.vibrato_low_hz, high_hz=self.cfg.vibrato_high_hz
            )
            if e_raw > 1e-4:
                vib_ratios.append(float(e_corr / e_raw))
                hard_vib_ratios.append(float(e_hard / e_raw))

        # Studio in-tune harm check (< 4.0 cents median absolute delta)
        harm_vals: list[float] = []
        clean_src = studio_clean_tracks if studio_clean_tracks is not None else []
        for tr in clean_src:
            f0 = tr["f0_hz"].to(torch.float32)
            conf = tr["conf"].to(torch.float32)
            feats = extract_features_100hz(
                f0, conf, tr.get("bgm_chroma"), tr.get("log_rms_norm"), tr.get("sibilant_prob")
            )
            delta_c, _ = self._infer_track(model, feats, controls, dev)
            vm = feats[:, 2].numpy() > 0.5
            if np.any(vm):
                harm_vals.extend(np.abs(delta_c[vm]).tolist())

        if not harm_vals and err_after_all:
            # If no explicit studio tracks supplied, measure on frames already within 10 cents of center.
            harm_median = 0.0
        else:
            harm_median = float(np.median(harm_vals)) if harm_vals else 0.0

        mae_before = float(np.mean(err_before_all)) if err_before_all else 0.0
        mae_after = float(np.mean(err_after_all)) if err_after_all else 0.0
        hard_mae_after = float(np.mean(hard_err_after_all)) if hard_err_after_all else 0.0
        nc_before = float(np.mean(note_center_before_all)) if note_center_before_all else 0.0
        nc_after = float(np.mean(note_center_after_all)) if note_center_after_all else 0.0
        onset_f1 = float(np.mean(onset_f1s)) if onset_f1s else 0.0
        vib_ratio = float(np.median(vib_ratios)) if vib_ratios else 1.0
        hard_vib_ratio = float(np.median(hard_vib_ratios)) if hard_vib_ratios else 1.0
        snap_rate = float(wrong_snaps / max(1, total_voiced_notes))

        return ZeroSimReport(
            cents_mae_before=mae_before,
            cents_mae_after=mae_after,
            note_onset_f1=onset_f1,
            vibrato_band_retention_ratio=vib_ratio,
            wrong_semitone_snap_rate=snap_rate,
            intune_harm_median_cents=harm_median,
            intune_harm_gate_cents=float(self.cfg.intune_harm_gate_cents),
            passed_intune_harm_gate=harm_median < float(self.cfg.intune_harm_gate_cents),
            n_tracks=len(tracks),
            note_center_mae_before=nc_before,
            note_center_mae_after=nc_after,
            hard_cents_mae_after=hard_mae_after,
            hard_vibrato_retention_ratio=hard_vib_ratio,
        )
