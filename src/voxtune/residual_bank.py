"""Layer 1 De-Sim: Empirical human pitch-error residual bank and transplant engine."""

from __future__ import annotations

import csv
import json
import random
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


# Bucket definitions for (leap_semitones_bin, register_bin, duration_bin)
LEAP_BINS = (-12.0, -5.0, -2.0, -0.5, 0.5, 2.0, 5.0, 12.0)
REGISTER_BINS = (0.0, 55.0, 62.0, 69.0, 76.0, 128.0)  # MIDI
DURATION_BINS = (0, 15, 35, 70, 150, 100000)          # frames @ 100 Hz


def _digitize_bin(value: float, edges: tuple[float | int, ...]) -> int:
    for i in range(len(edges) - 1):
        if value < edges[i + 1]:
            return i
    return len(edges) - 2


@dataclass
class ResidualTrajectory:
    """Single empirical note-level human pitch error trajectory in cents."""

    cents_error: np.ndarray  # float32 [L], measured (sung_midi - ref_note_midi) * 100
    leap_bin: int
    register_bin: int
    duration_bin: int
    source_id: str = ""


@dataclass
class NoteSegment:
    """Note segment metadata in 100 Hz frame coordinates."""

    start_frame: int
    end_frame: int
    pitch_midi: float


class RealResidualBank:
    """Bucketed empirical human pitch-error bank extracted from real sung takes.

    Captures authentic human scoop-ins, overshoot, register sag, breath drift,
    and vibrato-onset lag rather than synthetic Gaussian/sine perturbations.
    """

    def __init__(self, max_abs_cents: float = 200.0) -> None:
        self.max_abs_cents = float(max_abs_cents)
        self.buckets: dict[tuple[int, int, int], list[np.ndarray]] = {}
        self.all_trajectories: list[np.ndarray] = []

    def __len__(self) -> int:
        return len(self.all_trajectories)

    def add_trajectory(
        self,
        cents_error: np.ndarray,
        leap_semitones: float,
        note_midi: float,
        duration_frames: int,
    ) -> None:
        arr = np.asarray(cents_error, dtype=np.float32)
        if arr.size < 3 or not np.all(np.isfinite(arr)):
            return
        arr = np.clip(arr, -self.max_abs_cents, self.max_abs_cents)
        key = (
            _digitize_bin(leap_semitones, LEAP_BINS),
            _digitize_bin(note_midi, REGISTER_BINS),
            _digitize_bin(duration_frames, DURATION_BINS),
        )
        self.buckets.setdefault(key, []).append(arr)
        self.all_trajectories.append(arr)

    def ingest_utterance(
        self,
        sung_midi: np.ndarray,
        voiced_mask: np.ndarray,
        notes: Iterable[NoteSegment],
        center_remove_octave: bool = True,
    ) -> int:
        """Extract note-level pitch-error trajectories from a single aligned take."""
        added = 0
        prev_midi: float | None = None
        t = sung_midi.shape[0]
        for seg in notes:
            s = max(0, int(seg.start_frame))
            e = min(t, int(seg.end_frame))
            if e - s < 4:
                continue
            vm = voiced_mask[s:e] > 0.5
            if int(vm.sum()) < max(3, int(0.4 * (e - s))):
                prev_midi = seg.pitch_midi
                continue
            raw = sung_midi[s:e].astype(np.float32)
            diff_st = raw - float(seg.pitch_midi)
            if center_remove_octave:
                diff_st = diff_st - 12.0 * np.round(diff_st / 12.0)
            err_cents = diff_st * 100.0
            # Interpolate brief unvoiced gaps inside the note so trajectory stays smooth.
            if not np.all(vm):
                idx = np.arange(e - s)
                err_cents = np.interp(idx, idx[vm], err_cents[vm]).astype(np.float32)
            leap = 0.0 if prev_midi is None else float(seg.pitch_midi - prev_midi)
            # Only ingest realistic note-tracking errors (skip octave/label mismatches).
            if float(np.median(np.abs(err_cents))) <= self.max_abs_cents:
                self.add_trajectory(err_cents, leap, float(seg.pitch_midi), e - s)
                added += 1
            prev_midi = float(seg.pitch_midi)
        return added

    def sample(
        self,
        leap_semitones: float,
        note_midi: float,
        duration_frames: int,
        rng: random.Random | None = None,
    ) -> np.ndarray:
        """Sample and time-resample an empirical trajectory matching the note context."""
        r = rng or random
        if not self.all_trajectories:
            return np.zeros(max(1, duration_frames), dtype=np.float32)

        l_bin = _digitize_bin(leap_semitones, LEAP_BINS)
        r_bin = _digitize_bin(note_midi, REGISTER_BINS)
        d_bin = _digitize_bin(duration_frames, DURATION_BINS)

        candidates = self.buckets.get((l_bin, r_bin, d_bin))
        if not candidates:
            # Relax duration, then register, then global pool.
            candidates = [
                arr
                for (lb, rb, _), items in self.buckets.items()
                if lb == l_bin and rb == r_bin
                for arr in items
            ]
        if not candidates:
            candidates = [
                arr
                for (lb, _, _), items in self.buckets.items()
                if lb == l_bin
                for arr in items
            ]
        if not candidates:
            candidates = self.all_trajectories

        base = r.choice(candidates)
        if duration_frames <= 0:
            return np.zeros(0, dtype=np.float32)
        if base.shape[0] == duration_frames:
            return base.copy()
        src_x = np.linspace(0.0, 1.0, base.shape[0], dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, duration_frames, dtype=np.float32)
        return np.interp(dst_x, src_x, base).astype(np.float32)

    def transplant(
        self,
        target_midi: np.ndarray | torch.Tensor,
        notes: Iterable[NoteSegment],
        scale: float = 1.0,
        sign_flip_prob: float = 0.0,
        rng: random.Random | None = None,
        smooth_sigma_frames: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Transplant empirical human errors onto a studio target MIDI contour.

        Returns:
            corrupted_midi: float32 [T]
            injected_error_cents: float32 [T]
        """
        r = rng or random
        is_tensor = isinstance(target_midi, torch.Tensor)
        t_midi = (
            target_midi.detach().cpu().numpy().astype(np.float32)
            if is_tensor
            else np.asarray(target_midi, dtype=np.float32)
        )
        err = np.zeros_like(t_midi, dtype=np.float32)
        prev_midi: float | None = None
        total = t_midi.shape[0]

        for seg in notes:
            s = max(0, int(seg.start_frame))
            e = min(total, int(seg.end_frame))
            dur = e - s
            if dur <= 0:
                continue
            leap = 0.0 if prev_midi is None else float(seg.pitch_midi - prev_midi)
            traj = self.sample(leap, float(seg.pitch_midi), dur, rng=r) * float(scale)
            if sign_flip_prob > 0.0 and r.random() < sign_flip_prob:
                traj = -traj
            err[s:e] = np.clip(traj, -self.max_abs_cents, self.max_abs_cents)
            prev_midi = float(seg.pitch_midi)

        if smooth_sigma_frames > 0.0 and total >= 3:
            radius = max(1, int(round(smooth_sigma_frames * 2.5)))
            xs = np.arange(-radius, radius + 1, dtype=np.float32)
            k = np.exp(-0.5 * (xs / float(smooth_sigma_frames)) ** 2)
            k /= k.sum()
            err = np.convolve(np.pad(err, radius, mode="edge"), k, mode="valid").astype(np.float32)

        corrupted = np.where(t_midi > 0.0, t_midi + err / 100.0, 0.0).astype(np.float32)
        return corrupted, err

    def sample_structured_pitch_error(
        self,
        target_midi: np.ndarray | torch.Tensor,
        notes: Iterable[NoteSegment],
        *,
        singer_p75_midi: float = 64.0,
        scale: float = 1.0,
        dc_prob: float = 0.82,
        rng: random.Random | None = None,
        smooth_sigma_frames: float = 1.2,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Inject zero-centered empirical scoop/jitter plus realistic note-level DC pitch drift.

        Avoids the v1.0 zero-mean residual bank collapse by pairing empirical intra-note
        micro-trajectories with explicit per-note DC detuning, high-register flat sag,
        and leap overshoot/undershoot.
        """
        r = rng or random
        t_midi = (
            target_midi.detach().cpu().numpy().astype(np.float32)
            if isinstance(target_midi, torch.Tensor)
            else np.asarray(target_midi, dtype=np.float32)
        )
        err = np.zeros_like(t_midi, dtype=np.float32)
        prev_midi: float | None = None
        total = t_midi.shape[0]

        for seg in notes:
            s = max(0, int(seg.start_frame))
            e = min(total, int(seg.end_frame))
            dur = e - s
            if dur <= 0:
                continue
            leap = 0.0 if prev_midi is None else float(seg.pitch_midi - prev_midi)

            # 1. Zero-centered empirical intra-note scoop / jitter trajectory
            if self.all_trajectories:
                traj = self.sample(leap, float(seg.pitch_midi), dur, rng=r) * float(scale)
                m0 = int(0.2 * dur)
                m1 = max(m0 + 1, int(0.8 * dur))
                traj = traj - float(np.median(traj[m0:m1]))
                if r.random() < 0.5:
                    traj = -traj
            else:
                traj = np.zeros(dur, dtype=np.float32)

            # 2. Note-level DC intonation bias (moderate 12-52c + heavy 52-88c)
            dc_bias = 0.0
            if r.random() < dc_prob:
                sign = 1.0 if r.random() < 0.5 else -1.0
                if r.random() < 0.70:
                    dc_bias = sign * r.uniform(12.0, 52.0)
                else:
                    dc_bias = sign * r.uniform(52.0, 88.0)

            # 3. High-register flat sag correlated with register_rel
            if float(seg.pitch_midi) > float(singer_p75_midi) + 1.0 and r.random() < 0.45:
                reg_scale = min(1.5, (float(seg.pitch_midi) - float(singer_p75_midi)) / 7.0)
                dc_bias -= r.uniform(12.0, 42.0) * reg_scale

            note_err = traj + dc_bias

            # 4. Interval-leap transient overshoot / undershoot decaying over <=180ms
            if abs(leap) >= 3.0 and dur >= 6 and r.random() < 0.65:
                k_len = min(dur, 18)
                amp = (1.0 if r.random() < 0.5 else -1.0) * r.uniform(15.0, 38.0)
                decay = np.exp(-np.arange(k_len, dtype=np.float32) / max(3.0, k_len / 2.5))
                note_err[:k_len] += amp * decay

            err[s:e] = np.clip(note_err, -self.max_abs_cents, self.max_abs_cents)
            prev_midi = float(seg.pitch_midi)

        if smooth_sigma_frames > 0.0 and total >= 3:
            radius = max(1, int(round(smooth_sigma_frames * 2.5)))
            xs = np.arange(-radius, radius + 1, dtype=np.float32)
            k = np.exp(-0.5 * (xs / float(smooth_sigma_frames)) ** 2)
            k /= k.sum()
            err = np.convolve(np.pad(err, radius, mode="edge"), k, mode="valid").astype(np.float32)

        corrupted = np.where(t_midi > 0.0, t_midi + err / 100.0, 0.0).astype(np.float32)
        return corrupted, err

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        keys = sorted(self.buckets.keys())
        arrays: dict[str, np.ndarray] = {}
        meta = {"max_abs_cents": self.max_abs_cents, "buckets": []}
        idx = 0
        for key in keys:
            items = self.buckets[key]
            names = []
            for arr in items:
                name = f"t_{idx}"
                arrays[name] = arr.astype(np.float32)
                names.append(name)
                idx += 1
            meta["buckets"].append({"key": list(key), "names": names})
        arrays["_meta_json"] = np.array([json.dumps(meta)])
        np.savez_compressed(p, **arrays)

    @classmethod
    def load(cls, path: str | Path) -> RealResidualBank:
        data = np.load(Path(path), allow_pickle=False)
        meta = json.loads(str(data["_meta_json"][0]))
        bank = cls(max_abs_cents=float(meta.get("max_abs_cents", 200.0)))
        for entry in meta.get("buckets", []):
            key = tuple(int(v) for v in entry["key"])
            for name in entry["names"]:
                arr = data[name].astype(np.float32)
                bank.buckets.setdefault(key, []).append(arr)
                bank.all_trajectories.append(arr)
        return bank


def parse_vocadito_notes_csv(csv_path: str | Path, frame_rate_hz: float = 100.0) -> list[NoteSegment]:
    """Parse vocadito note annotation CSV (`start_time,pitch_hz,duration` or `start_time,duration,pitch_hz`)."""
    notes: list[NoteSegment] = []
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 3:
                continue
            try:
                start_s = float(row[0])
                c1 = float(row[1])
                c2 = float(row[2])
            except ValueError:
                continue
            if c1 >= 40.0 and c2 < 40.0:
                pitch_hz, dur_s = c1, c2
            else:
                dur_s, pitch_hz = c1, c2
            if pitch_hz <= 0.0 or dur_s <= 0.0:
                continue
            midi = 69.0 + 12.0 * np.log2(pitch_hz / 440.0)
            s_fr = int(round(start_s * frame_rate_hz))
            e_fr = int(round((start_s + dur_s) * frame_rate_hz))
            if e_fr > s_fr:
                notes.append(NoteSegment(s_fr, e_fr, float(midi)))
    return notes


def parse_vocadito_f0_csv(
    csv_path: str | Path, n_frames: int, frame_rate_hz: float = 100.0
) -> tuple[np.ndarray, np.ndarray]:
    """Parse vocadito F0 CSV (`time_s,f0_hz`) resampled onto the 100 Hz grid."""
    times: list[float] = []
    freqs: list[float] = []
    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row or len(row) < 2:
                continue
            try:
                times.append(float(row[0]))
                freqs.append(float(row[1]))
            except ValueError:
                continue
    if not times:
        return np.zeros(n_frames, dtype=np.float32), np.zeros(n_frames, dtype=np.float32)

    t_arr = np.asarray(times, dtype=np.float64)
    f_arr = np.asarray(freqs, dtype=np.float64)
    grid = np.arange(n_frames, dtype=np.float64) / float(frame_rate_hz)
    # Nearest neighbor for voicing, linear interpolation inside voiced runs
    idx = np.clip(np.searchsorted(t_arr, grid), 0, len(t_arr) - 1)
    f0_out = np.where(f_arr[idx] > 0.0, f_arr[idx], 0.0).astype(np.float32)
    voiced = (f0_out > 0.0).astype(np.float32)
    return f0_out, voiced


VOCADITO_ZENODO_URL = "https://zenodo.org/records/5578807/files/vocadito.zip?download=1"


def download_vocadito(dest_dir: str | Path, url: str = VOCADITO_ZENODO_URL) -> Path:
    """Download and extract the vocadito dataset (CC BY 4.0) from Zenodo."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    zip_path = dest / "vocadito.zip"
    if not (dest / "Audio").exists() and not (dest / "vocadito" / "Audio").exists():
        if not zip_path.exists():
            urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(dest)
    if (dest / "vocadito" / "Audio").exists():
        return dest / "vocadito"
    return dest
