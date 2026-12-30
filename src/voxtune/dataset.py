"""Layers 2 & 4 De-Sim datasets: GTSinger, Stage 2 unpaired real, and vocadito benchmark."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from voxtune.chroma import (
    extract_chroma_12d,
    synthesize_chord_chroma_from_midi,
    transpose_chroma_12d,
)
from voxtune.features import (
    CONTROLS_DIM,
    FEATURE_DIM,
    IDX_VOICED_MASK,
    compute_rms_and_sibilance,
    extract_features_100hz,
    hz_to_midi,
    midi_to_hz,
)
from voxtune.residual_bank import (
    NoteSegment,
    RealResidualBank,
    parse_vocadito_f0_csv,
    parse_vocadito_notes_csv,
)


@dataclass
class UtteranceItem:
    """In-memory 100 Hz feature/target bundle stored in compressed `.npz` corpus shards."""

    utterance_id: str
    raw_f0_hz: np.ndarray          # [T] float32 (observed/corrupted)
    fcpe_conf: np.ndarray          # [T] float32
    target_f0_hz: np.ndarray       # [T] float32 (clean studio target)
    note_boundaries: np.ndarray    # [T] float32 (0/1 onset markers)
    note_center_midi: np.ndarray   # [T] float32 (target note center MIDI)
    bgm_chroma: np.ndarray         # [T, 12] float32 (score-aligned or real BGM)
    log_rms_norm: np.ndarray       # [T] float32
    sibilant_prob: np.ndarray      # [T] float32
    ref_f0_hz: np.ndarray | None = None
    ref_conf: np.ndarray | None = None
    is_technique: bool = False
    is_paired: bool = True
    singer_p75_midi: float = 64.0


def build_boundary_and_center_targets(
    n_frames: int, notes: list[NoteSegment], sigma_frames: float = 1.5
) -> tuple[np.ndarray, np.ndarray]:
    """Convert note segments into soft onset boundary targets [T] and center MIDI [T]."""
    bounds = np.zeros(n_frames, dtype=np.float32)
    centers = np.zeros(n_frames, dtype=np.float32)
    radius = max(1, int(round(sigma_frames * 3.0)))
    for seg in notes:
        s = max(0, int(seg.start_frame))
        e = min(n_frames, int(seg.end_frame))
        if e <= s:
            continue
        centers[s:e] = float(seg.pitch_midi)
        lo = max(0, s - radius)
        hi = min(n_frames, s + radius + 1)
        xs = np.arange(lo, hi, dtype=np.float32) - float(s)
        gauss = np.exp(-0.5 * (xs / max(sigma_frames, 0.5)) ** 2)
        bounds[lo:hi] = np.maximum(bounds[lo:hi], gauss)
    return bounds, centers


def _smooth_1d_hann(x: torch.Tensor, win_len: int = 25) -> torch.Tensor:
    """Zero-phase Hann low-pass smoother for separating glide vs vibrato."""
    t = int(x.shape[0])
    if t < 3:
        return x
    k = min(win_len | 1, t if t % 2 == 1 else t - 1)
    if k < 3:
        return x
    pad = k // 2
    win = torch.hann_window(k, dtype=x.dtype, device=x.device)
    win = (win / win.sum().clamp_min(1e-8)).view(1, 1, k)
    padded = torch.nn.functional.pad(x.view(1, 1, t), (pad, pad), mode="replicate")
    return torch.nn.functional.conv1d(padded, win).view(t)


def canonicalize_target_midi_to_centers(
    tgt_midi: np.ndarray,
    center_midi: np.ndarray,
    max_bias_st: float = 0.45,
) -> np.ndarray:
    """Remove per-note steady-state DC drift from studio targets while preserving vibrato & glide."""
    out = tgt_midi.astype(np.float32).copy()
    n = min(out.shape[0], center_midi.shape[0])
    i = 0
    while i < n:
        c_val = float(center_midi[i])
        if c_val <= 0.0:
            i += 1
            continue
        j = i + 1
        while j < n and abs(float(center_midi[j]) - c_val) < 1e-3:
            j += 1
        span_m = out[i:j]
        valid = span_m > 0.0
        if int(valid.sum()) >= 4:
            bias = float(np.median(span_m[valid] - c_val))
            if abs(bias) <= max_bias_st:
                out[i:j] = np.where(valid, span_m - bias, 0.0).astype(np.float32)
        i = j
    return out


def compute_control_conditioned_delta_target(
    raw_midi_t: torch.Tensor,
    tgt_midi_t: torch.Tensor,
    center_t: torch.Tensor,
    voiced_t: torch.Tensor,
    register_rel: torch.Tensor,
    sibilant_prob: torch.Tensor,
    controls: torch.Tensor,
    *,
    is_identity: bool = False,
) -> torch.Tensor:
    """Compute target delta_cents conditioned on `[amount, speed, high_support, vib_preserve]`."""
    pitch_amount = float(controls[0].item())
    pitch_speed = float(controls[1].item())
    high_support = float(controls[2].item())
    vib_preserve = float(controls[3].item())
    both_voiced = (raw_midi_t > 0.0) & (tgt_midi_t > 0.0) & (voiced_t > 0.5)
    if is_identity or pitch_amount <= 0.0:
        return torch.zeros_like(raw_midi_t)

    # Decompose residual around note center into DC drift (removed), transient glide, and >3.7 Hz vibrato.
    has_center = both_voiced & (center_t > 0.0)
    resid_from_center = torch.where(has_center, tgt_midi_t - center_t, torch.zeros_like(tgt_midi_t))
    slow_27 = _smooth_1d_hann(resid_from_center, win_len=27)
    dc_55 = _smooth_1d_hann(slow_27, win_len=55)
    glide_st = slow_27 - dc_55
    vib_st = resid_from_center - slow_27

    smooth_tgt = _smooth_1d_hann(tgt_midi_t, win_len=27)
    vib_no_center = torch.where(both_voiced, tgt_midi_t - smooth_tgt, torch.zeros_like(tgt_midi_t))

    glide_keep = 1.0 - 0.85 * max(0.0, (pitch_speed - 0.25) / 0.75)
    eff_with_center = center_t + glide_keep * glide_st + vib_preserve * vib_st
    eff_without_center = smooth_tgt + vib_preserve * vib_no_center
    eff_tgt_midi = torch.where(has_center, eff_with_center, eff_without_center)

    reg_pos = register_rel.clamp(0.0, 1.5)
    eff_amount = torch.clamp(
        pitch_amount * (1.0 + 0.35 * (high_support - 0.5) * reg_pos), 0.0, 1.20
    )
    delta_target = torch.where(
        both_voiced,
        ((eff_tgt_midi - raw_midi_t) * 100.0).clamp(-300.0, 300.0),
        torch.zeros_like(raw_midi_t),
    )
    return delta_target * eff_amount * (1.0 - 0.85 * sibilant_prob)


def _crop_or_pad_1d(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    end = start + length
    if arr.shape[0] >= end:
        return arr[start:end].copy()
    chunk = arr[start:].copy()
    pad = length - chunk.shape[0]
    return np.pad(chunk, (0, pad), mode="constant", constant_values=0.0)


def _crop_or_pad_2d(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    end = start + length
    if arr.shape[0] >= end:
        return arr[start:end].copy()
    chunk = arr[start:].copy()
    pad = length - chunk.shape[0]
    return np.pad(chunk, ((0, pad), (0, 0)), mode="constant", constant_values=0.0)


class VoxTuneShardDataset(Dataset):
    """Stage 1 supervised dataset loaded from compact `.npz` De-Sim shards.

    Includes:
    - Transposition augmentation (simultaneous F0 + chroma circle shift)
    - `identity_ratio` (default 25%) zero-detune identity samples (`delta_target == 0`)
    - 50% reference-stream dropout during training
    - Control vector sampling matching expressive intent
    """

    def __init__(
        self,
        corpus_dir: str | Path,
        window_frames: int = 1000,
        identity_ratio: float = 0.25,
        ref_dropout_prob: float = 0.50,
        transpose_range_st: int = 5,
        guide_ref_aug_prob: float = 0.0,
        is_train: bool = True,
        seed: int = 42,
        residual_bank: RealResidualBank | None = None,
    ) -> None:
        self.corpus_dir = Path(corpus_dir)
        self.window_frames = int(window_frames)
        self.identity_ratio = float(identity_ratio)
        self.ref_dropout_prob = float(ref_dropout_prob)
        self.transpose_range_st = int(transpose_range_st)
        self.guide_ref_aug_prob = float(guide_ref_aug_prob)
        self.is_train = is_train
        self.rng = random.Random(seed)
        self.residual_bank = residual_bank
        self.files = sorted(self.corpus_dir.glob("*.npz"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = np.load(self.files[idx], allow_pickle=False)
        raw_f0 = data["raw_f0_hz"].astype(np.float32)
        conf = data["fcpe_conf"].astype(np.float32)
        target_f0 = data["target_f0_hz"].astype(np.float32)
        bounds = data["note_boundaries"].astype(np.float32)
        center_midi = data["note_center_midi"].astype(np.float32)
        chroma = data["bgm_chroma"].astype(np.float32)
        log_rms = data["log_rms_norm"].astype(np.float32)
        sib = data["sibilant_prob"].astype(np.float32)
        p75 = float(data["singer_p75_midi"][0]) if "singer_p75_midi" in data else 64.0
        ref_f0 = data["ref_f0_hz"].astype(np.float32) if "ref_f0_hz" in data else None
        ref_conf = data["ref_conf"].astype(np.float32) if "ref_conf" in data else None

        total = raw_f0.shape[0]
        if total > self.window_frames and self.is_train:
            start = self.rng.randint(0, total - self.window_frames)
        else:
            start = 0

        raw_f0 = _crop_or_pad_1d(raw_f0, start, self.window_frames)
        conf = _crop_or_pad_1d(conf, start, self.window_frames)
        target_f0 = _crop_or_pad_1d(target_f0, start, self.window_frames)
        bounds = _crop_or_pad_1d(bounds, start, self.window_frames)
        center_midi = _crop_or_pad_1d(center_midi, start, self.window_frames)
        chroma = _crop_or_pad_2d(chroma, start, self.window_frames)
        log_rms = _crop_or_pad_1d(log_rms, start, self.window_frames)
        sib = _crop_or_pad_1d(sib, start, self.window_frames)
        if ref_f0 is not None and ref_conf is not None:
            ref_f0 = _crop_or_pad_1d(ref_f0, start, self.window_frames)
            ref_conf = _crop_or_pad_1d(ref_conf, start, self.window_frames)

        # Canonicalize studio target note medians strictly to musical note centers
        tgt_midi_orig = hz_to_midi(torch.from_numpy(target_f0)).numpy()
        tgt_midi_canon = canonicalize_target_midi_to_centers(tgt_midi_orig, center_midi)
        target_f0 = midi_to_hz(torch.from_numpy(tgt_midi_canon)).numpy().astype(np.float32)

        # Pure zero-detune identity sample: feed center-canonicalized studio target as input.
        is_identity = self.is_train and (self.rng.random() < self.identity_ratio)
        if is_identity:
            raw_f0 = target_f0.copy()

        # Optional aligned guide-vocal reference F0 augmentation (improves ref_f0 tracking)
        if (
            self.is_train
            and ref_f0 is None
            and not is_identity
            and self.guide_ref_aug_prob > 0.0
            and self.rng.random() < self.guide_ref_aug_prob
        ):
            jitter_st = self.rng.uniform(-0.03, 0.03)
            g_midi = np.where(tgt_midi_canon > 0.0, tgt_midi_canon + jitter_st, 0.0).astype(np.float32)
            ref_f0 = midi_to_hz(torch.from_numpy(g_midi)).numpy().astype(np.float32)
            ref_conf = np.where(ref_f0 > 0.0, 0.88, 0.0).astype(np.float32)

        # Transposition augmentation keeping pitch + chroma strictly equivariant.
        shift_st = 0
        if self.is_train and self.transpose_range_st > 0:
            shift_st = self.rng.randint(-self.transpose_range_st, self.transpose_range_st)
        if shift_st != 0:
            factor = float(2.0 ** (shift_st / 12.0))
            raw_f0 = np.where(raw_f0 > 0.0, raw_f0 * factor, 0.0).astype(np.float32)
            target_f0 = np.where(target_f0 > 0.0, target_f0 * factor, 0.0).astype(np.float32)
            center_midi = np.where(center_midi > 0.0, center_midi + shift_st, 0.0).astype(np.float32)
            p75 += float(shift_st)
            if ref_f0 is not None:
                ref_f0 = np.where(ref_f0 > 0.0, ref_f0 * factor, 0.0).astype(np.float32)
            chroma_t = transpose_chroma_12d(torch.from_numpy(chroma), float(shift_st))
        else:
            chroma_t = torch.from_numpy(chroma)

        # Sample controls [pitch_amount, pitch_speed, high_note_support, vibrato_preserve].
        if self.is_train:
            r_mode = self.rng.random()
            if r_mode < 0.35:
                pitch_amount, pitch_speed, high_support, vib_preserve = 1.0, 0.35, 0.5, 1.0
            elif r_mode < 0.50:
                pitch_amount, pitch_speed, high_support, vib_preserve = 1.0, 1.0, 0.5, 0.0
            elif r_mode < 0.60:
                pitch_amount = 0.0
                pitch_speed = self.rng.uniform(0.0, 1.0)
                high_support = self.rng.uniform(0.0, 1.0)
                vib_preserve = self.rng.uniform(0.0, 1.0)
            else:
                pitch_amount = self.rng.uniform(0.35, 1.0)
                pitch_speed = self.rng.uniform(0.1, 1.0)
                high_support = self.rng.uniform(0.0, 1.0)
                vib_preserve = self.rng.uniform(0.0, 1.0)
            ref_drop = self.rng.random() < self.ref_dropout_prob
        else:
            pitch_amount, pitch_speed, high_support, vib_preserve = 1.0, 0.35, 0.5, 1.0
            ref_drop = False

        controls = torch.tensor(
            [pitch_amount, pitch_speed, high_support, vib_preserve], dtype=torch.float32
        )

        feats = extract_features_100hz(
            f0_hz=torch.from_numpy(raw_f0),
            fcpe_conf=torch.from_numpy(conf),
            bgm_chroma_12d=chroma_t,
            log_rms_norm=torch.from_numpy(log_rms),
            sibilant_prob=torch.from_numpy(sib),
            ref_f0_hz=None if ref_f0 is None else torch.from_numpy(ref_f0),
            ref_conf=None if ref_conf is None else torch.from_numpy(ref_conf),
            singer_p75_midi=p75,
            ref_dropout=ref_drop,
        )

        raw_midi_t = hz_to_midi(torch.from_numpy(raw_f0))
        tgt_midi_t = hz_to_midi(torch.from_numpy(target_f0))
        voiced_t = feats[:, IDX_VOICED_MASK]
        center_t = torch.from_numpy(center_midi)

        delta_target = compute_control_conditioned_delta_target(
            raw_midi_t=raw_midi_t,
            tgt_midi_t=tgt_midi_t,
            center_t=center_t,
            voiced_t=voiced_t,
            register_rel=feats[:, 1],
            sibilant_prob=feats[:, 9],
            controls=controls,
            is_identity=is_identity,
        )

        center_valid = (center_t > 0.0) & (raw_midi_t > 0.0) & (voiced_t > 0.5)
        center_delta = torch.where(
            center_valid,
            ((center_t - raw_midi_t) * 100.0).clamp(-300.0, 300.0),
            torch.zeros_like(raw_midi_t),
        )

        return {
            "features": feats,
            "controls": controls,
            "delta_target_cents": delta_target,
            "note_boundaries": torch.from_numpy(bounds),
            "note_center_delta_cents": center_delta,
            "voiced_mask": voiced_t,
            "raw_midi": raw_midi_t,
            "bgm_chroma": chroma_t,
            "is_identity": torch.tensor(1.0 if is_identity else 0.0, dtype=torch.float32),
        }


class Stage2UnpairedRealDataset(Dataset):
    """Stage 2 dataset of unpaired real vocal + accompaniment 100 Hz shards."""

    def __init__(
        self,
        shards_dir: str | Path,
        window_frames: int = 1000,
        identity_ratio: float = 0.25,
        seed: int = 123,
    ) -> None:
        self.shards_dir = Path(shards_dir)
        self.window_frames = int(window_frames)
        self.identity_ratio = float(identity_ratio)
        self.rng = random.Random(seed)
        self.files = sorted(self.shards_dir.glob("*.npz"))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        data = np.load(self.files[idx], allow_pickle=False)
        raw_f0 = data["raw_f0_hz"].astype(np.float32)
        conf = data["fcpe_conf"].astype(np.float32)
        chroma = data["bgm_chroma"].astype(np.float32)
        log_rms = data["log_rms_norm"].astype(np.float32)
        sib = data["sibilant_prob"].astype(np.float32)
        p75 = float(data["singer_p75_midi"][0]) if "singer_p75_midi" in data else 64.0
        is_studio_clean = bool(data["is_studio_clean"][0]) if "is_studio_clean" in data else False

        total = raw_f0.shape[0]
        start = self.rng.randint(0, total - self.window_frames) if total > self.window_frames else 0

        raw_f0 = _crop_or_pad_1d(raw_f0, start, self.window_frames)
        conf = _crop_or_pad_1d(conf, start, self.window_frames)
        chroma = _crop_or_pad_2d(chroma, start, self.window_frames)
        log_rms = _crop_or_pad_1d(log_rms, start, self.window_frames)
        sib = _crop_or_pad_1d(sib, start, self.window_frames)

        feats = extract_features_100hz(
            f0_hz=torch.from_numpy(raw_f0),
            fcpe_conf=torch.from_numpy(conf),
            bgm_chroma_12d=torch.from_numpy(chroma),
            log_rms_norm=torch.from_numpy(log_rms),
            sibilant_prob=torch.from_numpy(sib),
            singer_p75_midi=p75,
        )
        controls = torch.tensor(
            [1.0, self.rng.uniform(0.3, 1.0), self.rng.uniform(0.0, 1.0), self.rng.uniform(0.2, 1.0)],
            dtype=torch.float32,
        )
        raw_midi_t = hz_to_midi(torch.from_numpy(raw_f0))
        return {
            "features": feats,
            "controls": controls,
            "voiced_mask": feats[:, IDX_VOICED_MASK],
            "raw_midi": raw_midi_t,
            "bgm_chroma": torch.from_numpy(chroma),
            "is_identity": torch.tensor(1.0 if is_studio_clean else 0.0, dtype=torch.float32),
        }


def load_gtsinger_metadata(gtsinger_root: str | Path) -> list[dict[str, Any]]:
    """Scan a GTSinger directory and return Control vs Technique utterance entries."""
    root = Path(gtsinger_root)
    entries: list[dict[str, Any]] = []
    if not root.exists():
        return entries

    # GTSinger metadata JSON files or folder convention (<Lang>/<Singer>/<Technique>/<Group>/...)
    meta_files = sorted(root.rglob("*.json"))
    if meta_files:
        for mf in meta_files:
            if mf.name.startswith("."):
                continue
            try:
                data = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            for item in data:
                wav_rel = item.get("wav_fn")
                if not wav_rel:
                    continue
                tech = str(item.get("technique", "Control"))
                entries.append(
                    {
                        "id": str(item.get("item_name", Path(wav_rel).stem)),
                        "wav_path": str(root / wav_rel),
                        "technique": tech,
                        "is_technique": tech.lower() != "control",
                        "ep_pitches": item.get("ep_pitches", []),
                        "ep_notedurs": item.get("ep_notedurs", []),
                        "singer": str(item.get("singer", "unknown")),
                    }
                )
        return entries

    # Fallback: scan wav files directly
    for wav in sorted(root.rglob("*.wav")):
        is_tech = "control" not in str(wav).lower()
        entries.append(
            {
                "id": wav.stem,
                "wav_path": str(wav),
                "technique": "Technique" if is_tech else "Control",
                "is_technique": is_tech,
                "ep_pitches": [],
                "ep_notedurs": [],
                "singer": wav.parent.name,
            }
        )
    return entries


def load_vocadito_benchmark(
    vocadito_root: str | Path,
    sample_rate: int = 48000,
    hop_length: int = 480,
    align_concert_pitch: bool = True,
) -> list[dict[str, Any]]:
    """Load vocadito tracks for the 100% Zero-Sim Benchmark."""
    root = Path(vocadito_root)
    audio_dir = root / "Audio"
    notes_dir = root / "Annotations" / "Notes"
    f0_dir = root / "Annotations" / "F0"
    if not audio_dir.exists():
        return []

    items: list[dict[str, Any]] = []
    for wav_path in sorted(audio_dir.glob("*.wav")):
        stem = wav_path.stem
        track_id = stem.replace("vocadito_", "")
        note_candidates = sorted(notes_dir.glob(f"vocadito_{track_id}_notesA*.csv"))
        f0_path = f0_dir / f"vocadito_{track_id}_f0.csv"
        if not note_candidates or not f0_path.exists():
            continue

        audio_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
        wav = torch.from_numpy(audio_np)
        if wav.ndim == 2:
            wav = wav.mean(dim=1)
        if sr != sample_rate:
            import torchaudio

            wav = torchaudio.functional.resample(wav, sr, sample_rate)

        n_frames = max(1, int(round(wav.shape[0] / float(hop_length))))
        f0_np, voiced_np = parse_vocadito_f0_csv(f0_path, n_frames)
        raw_notes = parse_vocadito_notes_csv(note_candidates[0])
        if align_concert_pitch and raw_notes:
            weights = np.array(
                [max(1, seg.end_frame - seg.start_frame) for seg in raw_notes], dtype=np.float64
            )
            pitches = np.array([seg.pitch_midi for seg in raw_notes], dtype=np.float64)
            angles = 2.0 * np.pi * pitches
            delta_track = float(
                np.arctan2(np.sum(weights * np.sin(angles)), np.sum(weights * np.cos(angles)))
                / (2.0 * np.pi)
            )
            factor = float(2.0 ** (-delta_track / 12.0))
            f0_np = np.where(f0_np > 0.0, f0_np * factor, 0.0).astype(np.float32)
            notes = [
                NoteSegment(
                    seg.start_frame,
                    seg.end_frame,
                    float(np.round(seg.pitch_midi - delta_track)),
                )
                for seg in raw_notes
            ]
        else:
            notes = raw_notes

        bounds, center_midi = build_boundary_and_center_targets(n_frames, notes)
        log_rms, sib = compute_rms_and_sibilance(wav, sample_rate, hop_length, n_frames)
        chroma = synthesize_chord_chroma_from_midi(
            torch.from_numpy(center_midi), torch.from_numpy(center_midi > 0.0)
        )
        items.append(
            {
                "track_id": stem,
                "f0_hz": torch.from_numpy(f0_np),
                "conf": torch.from_numpy(voiced_np * 0.9),
                "notes": notes,
                "note_boundaries": torch.from_numpy(bounds),
                "note_center_midi": torch.from_numpy(center_midi),
                "bgm_chroma": chroma,
                "log_rms_norm": log_rms,
                "sibilant_prob": sib,
            }
        )
    return items


def canonicalize_clean_f0_to_12tet(
    raw_f0_hz: np.ndarray,
    conf: np.ndarray,
    log_rms_norm: np.ndarray | None = None,
    sibilant_prob: np.ndarray | None = None,
    voicing_conf_threshold: float = 0.35,
    max_bias_st: float = 0.50,
) -> np.ndarray:
    """Shift per-note steady medians onto 12-TET centers while preserving vibrato and transient glides."""
    from voxtune.streaming_sources import segment_notes_from_f0

    f0 = np.asarray(raw_f0_hz, dtype=np.float32)
    c = np.asarray(conf, dtype=np.float32)
    n = f0.shape[0]
    if n == 0:
        return f0.copy()
    raw_midi = hz_to_midi(torch.from_numpy(f0)).numpy().astype(np.float32)
    vm = (f0 > 0.0) & np.isfinite(f0) & (c >= float(voicing_conf_threshold))
    if not np.any(vm):
        return f0.copy()

    notes = segment_notes_from_f0(
        raw_midi,
        vm.astype(np.float32),
        log_rms_norm=log_rms_norm,
        sibilant_prob=sibilant_prob,
    )
    _, center_midi = build_boundary_and_center_targets(n, notes)
    canon_midi = canonicalize_target_midi_to_centers(raw_midi, center_midi, max_bias_st=max_bias_st)

    # Also zero-center any short voiced blips outside segmented notes so every voiced span is 12-TET centered.
    unseg = vm & (center_midi <= 0.0)
    i = 0
    while i < n:
        if not unseg[i]:
            i += 1
            continue
        j = i + 1
        while j < n and unseg[j]:
            j += 1
        span = canon_midi[i:j]
        valid = span > 0.0
        if np.any(valid):
            med = float(np.median(span[valid]))
            bias = med - float(np.round(med))
            if abs(bias) <= max_bias_st:
                canon_midi[i:j] = np.where(valid, span - bias, 0.0).astype(np.float32)
        i = j

    out_hz = midi_to_hz(torch.from_numpy(canon_midi)).numpy().astype(np.float32)
    return np.where(f0 > 0.0, out_hz, 0.0).astype(np.float32)


def load_studio_clean_eval_shards(
    clean_dir: str | Path,
    canonicalize_centers: bool = True,
) -> list[dict[str, Any]]:
    """Load clean uncorrupted studio `.npz` tracks for the `< 4.0 cents` Zero-Harm Gate."""
    root = Path(clean_dir)
    if not root.is_dir():
        return []
    tracks: list[dict[str, Any]] = []
    for npz_p in sorted(root.glob("*.npz")):
        try:
            data = np.load(npz_p, allow_pickle=False)
            raw_f0 = data["raw_f0_hz"].astype(np.float32)
            conf = data["fcpe_conf"].astype(np.float32)
            chroma = data["bgm_chroma"].astype(np.float32)
            log_rms = data["log_rms_norm"].astype(np.float32)
            sib = data["sibilant_prob"].astype(np.float32)
            chroma_t = torch.from_numpy(chroma)
            if canonicalize_centers:
                orig_midi = hz_to_midi(torch.from_numpy(raw_f0))
                raw_f0 = canonicalize_clean_f0_to_12tet(
                    raw_f0, conf, log_rms_norm=log_rms, sibilant_prob=sib
                )
                canon_midi = hz_to_midi(torch.from_numpy(raw_f0))
                valid = (orig_midi > 0.0) & (canon_midi > 0.0)
                if bool(valid.any()):
                    global_bias_st = float(torch.median(orig_midi[valid] - canon_midi[valid]).item())
                    if abs(global_bias_st) > 1e-4 and abs(global_bias_st) <= 0.50:
                        chroma_t = transpose_chroma_12d(chroma_t, -global_bias_st)
            tracks.append(
                {
                    "track_id": npz_p.stem,
                    "f0_hz": torch.from_numpy(raw_f0),
                    "conf": torch.from_numpy(conf),
                    "bgm_chroma": chroma_t,
                    "log_rms_norm": torch.from_numpy(log_rms),
                    "sibilant_prob": torch.from_numpy(sib),
                }
            )
        except Exception:
            continue
    return tracks


def generate_synthetic_shard(
    out_path: str | Path,
    n_frames: int = 1000,
    seed: int = 0,
    residual_bank: RealResidualBank | None = None,
    max_detune_cents: float = 55.0,
) -> Path:
    """Create a deterministic synthetic `.npz` shard for smoke tests and offline CI."""
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Generate realistic melodic phrase (5-8 notes)
    base_midi = rng.choice([55, 57, 60, 62, 64, 65, 67])
    scale = [0, 2, 4, 5, 7, 9, 11, 12]
    notes: list[NoteSegment] = []
    target_midi = np.zeros(n_frames, dtype=np.float32)
    cursor = rng.randint(5, 25)
    while cursor < n_frames - 40:
        dur = rng.randint(45, 130)
        end = min(n_frames - 10, cursor + dur)
        pitch = float(base_midi + rng.choice(scale))
        notes.append(NoteSegment(cursor, end, pitch))
        # Subtle natural 5.5 Hz vibrato on longer notes
        t_local = np.arange(end - cursor, dtype=np.float32) / 100.0
        vib = (0.14 * np.sin(2.0 * np.pi * 5.5 * t_local) * np.clip(t_local / 0.25, 0.0, 1.0)) if dur > 70 else 0.0
        target_midi[cursor:end] = pitch + vib
        cursor = end + rng.randint(4, 15)

    voiced = (target_midi > 0.0).astype(np.float32)
    if residual_bank is not None and len(residual_bank) > 0:
        raw_midi, _ = residual_bank.transplant(target_midi, notes, scale=1.0, rng=rng)
    else:
        err = np.zeros(n_frames, dtype=np.float32)
        for seg in notes:
            bias = np_rng.uniform(-max_detune_cents, max_detune_cents)
            err[seg.start_frame : seg.end_frame] = bias
        raw_midi = np.where(voiced > 0.5, target_midi + err / 100.0, 0.0).astype(np.float32)

    bounds, centers = build_boundary_and_center_targets(n_frames, notes)
    chroma = synthesize_chord_chroma_from_midi(
        torch.from_numpy(centers), torch.from_numpy(voiced), key_root_pc=base_midi % 12
    ).numpy()
    raw_f0 = midi_to_hz(torch.from_numpy(raw_midi)).numpy()
    tgt_f0 = midi_to_hz(torch.from_numpy(target_midi)).numpy()
    conf = np.where(voiced > 0.5, 0.92, 0.05).astype(np.float32)
    log_rms = np.where(voiced > 0.5, 0.4, -0.8).astype(np.float32)
    sib = np.zeros(n_frames, dtype=np.float32)

    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        p,
        raw_f0_hz=raw_f0,
        fcpe_conf=conf,
        target_f0_hz=tgt_f0,
        note_boundaries=bounds,
        note_center_midi=centers,
        bgm_chroma=chroma,
        log_rms_norm=log_rms,
        sibilant_prob=sib,
        singer_p75_midi=np.array([float(base_midi + 7)], dtype=np.float32),
        is_studio_clean=np.array([0], dtype=np.int32),
    )
    return p
