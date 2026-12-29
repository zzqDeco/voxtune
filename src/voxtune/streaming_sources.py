# SPDX-License-Identifier: Apache-2.0
"""Online HuggingFace GTSinger streamer, multitrack .pt shard miner, and tar-pack syncer."""

from __future__ import annotations

import concurrent.futures
import hashlib
import io
import json
import os
import random
import shutil
import subprocess
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import soundfile as sf
import torch
from scipy.signal import medfilt

from voxtune.acoustic_loop import WaveformPitchCorruptor
from voxtune.chroma import extract_chroma_12d, synthesize_chord_chroma_from_midi
from voxtune.dataset import build_boundary_and_center_targets
from voxtune.features import compute_rms_and_sibilance, hz_to_midi
from voxtune.residual_bank import NoteSegment, RealResidualBank

GTSINGER_BASE_URL = "https://huggingface.co/datasets/GTSinger/GTSinger/resolve/main"
GTSINGER_LANG_WEIGHTS: tuple[tuple[str, float], ...] = (
    ("Chinese", 0.55),
    ("Japanese", 0.20),
    ("Korean", 0.125),
    ("English", 0.125),
)
_SILENCE_PHONES = frozenset({"<AP>", "<SP>", "AP", "SP", "sil", ""})
_SPLIT_NAMES = ("stage1_train", "stage1_val", "stage2", "studio_clean_eval")


def parse_gtsinger_notes(
    entry: dict[str, Any],
    n_frames: int | None = None,
    frame_rate_hz: float = 100.0,
) -> list[NoteSegment]:
    """Convert a GTSinger metadata entry into frame-accurate `NoteSegment`s.

    Uses real phoneme durations (`ph_durs`) rather than `ep_notedurs` (which repeats
    the whole musical note duration on every phoneme belonging to that note).
    Merges adjacent voiced phonemes into the same segment iff `ep_pitches` matches
    AND `ph2words` matches (splitting re-articulated same-pitch syllables and
    intra-syllable melisma/glissando steps).
    """
    ep_pitches = entry.get("ep_pitches") or []
    ph_durs = entry.get("ph_durs") or []
    phones = entry.get("ph") or []
    ph2words = entry.get("ph2words") or []

    count = min(len(ep_pitches), len(ph_durs))
    if count <= 0:
        return []

    segments: list[NoteSegment] = []
    t_sec = 0.0
    prev_word: int | None = None
    prev_pitch: float | None = None

    for k in range(count):
        try:
            dur = float(ph_durs[k])
            pitch = float(ep_pitches[k])
        except (TypeError, ValueError):
            continue
        if dur <= 0.0:
            continue

        s_fr = int(round(t_sec * frame_rate_hz))
        t_sec += dur
        e_fr = int(round(t_sec * frame_rate_hz))
        if n_frames is not None:
            s_fr = max(0, min(s_fr, n_frames))
            e_fr = max(0, min(e_fr, n_frames))
        if e_fr <= s_fr:
            prev_word = None
            prev_pitch = None
            continue

        ph_tok = str(phones[k]).strip() if k < len(phones) else ""
        word_idx = int(ph2words[k]) if k < len(ph2words) else None

        if pitch <= 0.0 or ph_tok in _SILENCE_PHONES:
            prev_word = None
            prev_pitch = None
            continue

        can_merge = (
            bool(segments)
            and prev_pitch is not None
            and pitch == prev_pitch
            and word_idx is not None
            and prev_word is not None
            and word_idx == prev_word
        )
        if can_merge:
            segments[-1].end_frame = max(segments[-1].end_frame, e_fr)
        else:
            segments.append(NoteSegment(s_fr, e_fr, pitch))
        prev_word = word_idx
        prev_pitch = pitch

    return segments


def segment_notes_from_f0(
    midi: np.ndarray,
    voiced_mask: np.ndarray,
    min_note_frames: int = 8,
    split_semitones: float = 0.65,
    log_rms_norm: np.ndarray | None = None,
    sibilant_prob: np.ndarray | None = None,
) -> list[NoteSegment]:
    """Segment a voiced MIDI contour into note candidates using median filtering
    and optional energy-dip / sibilant re-articulation cues for same-pitch notes."""
    n = int(midi.shape[0])
    if n == 0:
        return []
    vm = (voiced_mask > 0.5) & np.isfinite(midi) & (midi > 0.0)
    if not np.any(vm):
        return []

    rms_arr = (
        np.asarray(log_rms_norm, dtype=np.float32)
        if log_rms_norm is not None and len(log_rms_norm) >= n
        else None
    )
    sib_arr = (
        np.asarray(sibilant_prob, dtype=np.float32)
        if sibilant_prob is not None and len(sibilant_prob) >= n
        else None
    )

    raw_spans: list[tuple[int, int]] = []
    start = -1
    gap = 0
    for i in range(n):
        if vm[i]:
            if start < 0:
                start = i
            gap = 0
        else:
            if start >= 0:
                gap += 1
                if gap >= 4:
                    raw_spans.append((start, i - gap + 1))
                    start = -1
                    gap = 0
    if start >= 0:
        raw_spans.append((start, n - gap))

    segments: list[NoteSegment] = []
    for sp_s, sp_e in raw_spans:
        seg_m = midi[sp_s:sp_e].astype(np.float32)
        seg_v = vm[sp_s:sp_e]
        if int(seg_v.sum()) < min_note_frames:
            continue
        # Interpolate brief <=3-frame unvoiced holes before median smoothing
        idx = np.arange(sp_e - sp_s)
        filled = np.interp(idx, idx[seg_v], seg_m[seg_v]).astype(np.float32)
        win = 7 if filled.shape[0] >= 7 else (filled.shape[0] | 1)
        if win >= 3:
            smooth = medfilt(filled, kernel_size=win).astype(np.float32)
        else:
            smooth = filled

        seg_rms = rms_arr[sp_s:sp_e] if rms_arr is not None else None
        seg_sib = sib_arr[sp_s:sp_e] if sib_arr is not None else None

        cur_s = 0
        anchor = float(smooth[0])
        local_segs: list[NoteSegment] = []
        span_len = smooth.shape[0]
        for j in range(1, span_len):
            pitch_jump = abs(float(smooth[j]) - anchor) >= split_semitones
            reartic = False
            if (
                not pitch_jump
                and (j - cur_s) >= min_note_frames
                and (span_len - j) >= min_note_frames
            ):
                if (
                    seg_sib is not None
                    and float(seg_sib[j]) >= 0.42
                    and float(seg_sib[j - 1]) < 0.42
                ):
                    reartic = True
                elif seg_rms is not None and j + 1 < span_len:
                    cur_v = float(seg_rms[j])
                    if cur_v <= float(seg_rms[j - 1]) and cur_v < float(seg_rms[j + 1]):
                        prev_peak = float(np.max(seg_rms[max(cur_s, j - 6) : j]))
                        next_peak = float(np.max(seg_rms[j + 1 : min(span_len, j + 7)]))
                        if (prev_peak - cur_v) >= 0.22 and (next_peak - cur_v) >= 0.16:
                            reartic = True

            if pitch_jump or reartic:
                sub = smooth[cur_s:j]
                if sub.size >= 3:
                    p = float(np.round(np.median(sub)))
                    local_segs.append(NoteSegment(sp_s + cur_s, sp_s + j, p))
                cur_s = j
                anchor = float(smooth[j])
        sub = smooth[cur_s:]
        if sub.size >= 3:
            p = float(np.round(np.median(sub)))
            local_segs.append(NoteSegment(sp_s + cur_s, sp_e, p))

        # Merge short micro-segments into adjacent notes when close in pitch
        merged: list[NoteSegment] = []
        for seg in local_segs:
            dur = seg.end_frame - seg.start_frame
            if (
                dur < min_note_frames
                and merged
                and abs(seg.pitch_midi - merged[-1].pitch_midi) <= 0.45
            ):
                merged[-1].end_frame = seg.end_frame
            elif dur >= min_note_frames:
                merged.append(seg)
            elif merged and seg.start_frame - merged[-1].end_frame <= 2:
                if abs(seg.pitch_midi - merged[-1].pitch_midi) <= 0.5:
                    merged[-1].end_frame = seg.end_frame
        segments.extend(merged)

    return segments


def score_vocal_intonation_purity(
    raw_midi: np.ndarray,
    voiced_mask: np.ndarray,
    bgm_chroma: np.ndarray,
) -> dict[str, float]:
    """Measure steady-note intonation purity relative to semitone grid and accompaniment key."""
    n = int(raw_midi.shape[0])
    if n == 0:
        return {
            "voiced_ratio": 0.0,
            "median_semitone_dev_cents": 999.0,
            "median_off_scale_cents": 999.0,
        }
    vm = (voiced_mask > 0.5) & np.isfinite(raw_midi) & (raw_midi > 0.0)
    voiced_ratio = float(np.mean(vm))
    if int(vm.sum()) < 16:
        return {
            "voiced_ratio": voiced_ratio,
            "median_semitone_dev_cents": 999.0,
            "median_off_scale_cents": 999.0,
        }

    diff1 = np.abs(np.diff(raw_midi, prepend=raw_midi[:1]))
    steady = vm & (diff1 < 0.08)
    if int(steady.sum()) < 12:
        steady = vm

    m_s = raw_midi[steady].astype(np.float64)
    semitone_dev = np.abs(m_s - np.round(m_s)) * 100.0
    med_st_dev = float(np.median(semitone_dev))

    chroma_arr = np.asarray(bgm_chroma, dtype=np.float64)
    if chroma_arr.ndim == 2 and chroma_arr.shape[1] == 12:
        pc_energy = np.sum(np.maximum(chroma_arr, 0.0), axis=0)
    else:
        pc_energy = np.zeros(12, dtype=np.float64)

    if float(np.sum(pc_energy)) > 1e-6:
        scale_pcs = np.argsort(pc_energy)[-7:].astype(np.float64)
    else:
        scale_pcs = np.arange(12, dtype=np.float64)

    pcs_sung = np.mod(m_s, 12.0)[:, None]  # [N, 1]
    dist = np.abs(np.mod(pcs_sung - scale_pcs[None, :] + 6.0, 12.0) - 6.0)
    off_scale_cents = np.min(dist, axis=1) * 100.0
    med_off_scale = float(np.median(off_scale_cents))

    return {
        "voiced_ratio": voiced_ratio,
        "median_semitone_dev_cents": med_st_dev,
        "median_off_scale_cents": med_off_scale,
    }


def _fetch_bytes_with_backoff(url: str, max_attempts: int = 4, timeout: int = 45) -> bytes | None:
    for attempt in range(1, max_attempts + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "VoxTune/0.1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            msg = str(exc)
            if "404" in msg:
                return None
            wait_s = min(30.0, (2.0 ** attempt) + random.uniform(0.0, 1.0))
            if attempt < max_attempts:
                time.sleep(wait_s)
    return None


def _decode_audio_bytes_48k_mono(raw: bytes, target_sr: int = 48000) -> torch.Tensor | None:
    """Decode audio bytes (WAV/FLAC/OGG) into mono float32 tensor at `target_sr`."""
    wav: torch.Tensor | None = None
    sr = target_sr
    try:
        data, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        arr = np.asarray(data, dtype=np.float32)
        if arr.ndim == 2:
            arr = arr.mean(axis=1)
        wav = torch.from_numpy(arr.copy())
    except Exception:
        cmd = [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-ac",
            "1",
            "-ar",
            str(target_sr),
            "-f",
            "f32le",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, input=raw, capture_output=True, timeout=30, check=False)
            if proc.returncode == 0 and len(proc.stdout) >= 400:
                arr = np.frombuffer(proc.stdout, dtype=np.float32).copy()
                wav = torch.from_numpy(arr)
                sr = target_sr
        except Exception:
            return None

    if wav is None or wav.numel() < target_sr:
        return None
    if sr != target_sr:
        import torchaudio

        wav = torchaudio.functional.resample(wav, orig_freq=sr, new_freq=target_sr)
    return torch.nan_to_num(wav, nan=0.0, posinf=0.0, neginf=0.0)


def _deterministic_is_val(key: str, val_mod_256: int = 26) -> bool:
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    return int(digest[0]) < val_mod_256


class TarPackSyncer:
    """Buffers local `.npz` shards and atomically flushes `.tar` packs to backup storage."""

    def __init__(
        self,
        local_root: Path,
        backup_dir: Path | None = None,
        pack_size: int = 400,
    ) -> None:
        self.local_root = Path(local_root)
        self.backup_dir = Path(backup_dir) if backup_dir is not None else None
        self.pack_size = max(1, int(pack_size))
        self._pending: dict[str, list[Path]] = {s: [] for s in _SPLIT_NAMES}
        self._pack_idx: dict[str, int] = {s: 0 for s in _SPLIT_NAMES}
        self.done_ids: set[str] = set()
        for s in _SPLIT_NAMES:
            (self.local_root / s).mkdir(parents=True, exist_ok=True)
        if self.backup_dir is not None:
            self.backup_dir.mkdir(parents=True, exist_ok=True)

    @property
    def _progress_path(self) -> Path | None:
        return None if self.backup_dir is None else (self.backup_dir / "corpus_progress.json")

    def restore_from_backup(self) -> dict[str, int]:
        """Extract previously flushed `.tar` packs and restore `done_ids` ledger."""
        restored: dict[str, int] = {s: 0 for s in _SPLIT_NAMES}
        if self.backup_dir is None or not self.backup_dir.is_dir():
            return restored

        prog = self._progress_path
        if prog is not None and prog.is_file():
            try:
                data = json.loads(prog.read_text(encoding="utf-8"))
                self.done_ids = set(data.get("done_ids", []))
                for s in _SPLIT_NAMES:
                    self._pack_idx[s] = int(data.get("pack_idx", {}).get(s, 0))
            except Exception:
                pass

        for s in _SPLIT_NAMES:
            dst_dir = self.local_root / s
            dst_dir.mkdir(parents=True, exist_ok=True)
            tars = sorted(self.backup_dir.glob(f"{s}_pack_*.tar"))
            for tp in tars:
                try:
                    with tarfile.open(tp, "r") as tf:
                        for member in tf.getmembers():
                            if not member.isfile() or ".." in member.name or member.name.startswith("/"):
                                continue
                            target = dst_dir / Path(member.name).name
                            if not target.exists():
                                src = tf.extractfile(member)
                                if src is not None:
                                    target.write_bytes(src.read())
                                    restored[s] += 1
                except Exception as exc:
                    print(f"[corpus] WARNING: failed restoring {tp.name}: {exc}", flush=True)
            self._pack_idx[s] = max(self._pack_idx[s], len(tars))
        return restored

    def record_written(self, split: str, path: Path, item_id: str | None = None) -> None:
        if item_id:
            self.done_ids.add(item_id)
        if split not in self._pending:
            self._pending[split] = []
            self._pack_idx[split] = 0
        self._pending[split].append(path)
        if self.backup_dir is not None and len(self._pending[split]) >= self.pack_size:
            self.flush_split(split)

    def flush_split(self, split: str) -> Path | None:
        if self.backup_dir is None:
            self._pending.get(split, []).clear()
            return None
        items = [p for p in self._pending.get(split, []) if p.is_file()]
        if not items:
            self._pending[split] = []
            return None
        idx = self._pack_idx.get(split, 0)
        out_tar = self.backup_dir / f"{split}_pack_{idx:03d}.tar"
        tmp_tar = out_tar.with_suffix(".tar.tmp")
        try:
            with tarfile.open(tmp_tar, "w") as tf:
                for fp in items:
                    tf.add(str(fp), arcname=fp.name)
            tmp_tar.replace(out_tar)
            self._pack_idx[split] = idx + 1
            self._pending[split] = []
            self._write_progress()
            return out_tar
        except Exception as exc:
            tmp_tar.unlink(missing_ok=True)
            print(f"[corpus] WARNING: failed flushing {out_tar.name}: {exc}", flush=True)
            return None

    def flush_all(self) -> None:
        for s in list(self._pending.keys()):
            self.flush_split(s)
        self._write_progress()

    def _write_progress(self) -> None:
        prog = self._progress_path
        if prog is None:
            return
        tmp = prog.with_suffix(".json.tmp")
        payload = {
            "done_ids": sorted(self.done_ids),
            "pack_idx": dict(self._pack_idx),
            "updated_at": time.time(),
        }
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(prog)


def _save_stage1_npz(
    path: Path,
    raw_f0: np.ndarray,
    raw_conf: np.ndarray,
    tgt_f0: np.ndarray,
    bounds: np.ndarray,
    centers: np.ndarray,
    chroma: np.ndarray,
    log_rms: np.ndarray,
    sib: np.ndarray,
    p75: float,
    ref_f0: np.ndarray | None = None,
    ref_conf: np.ndarray | None = None,
    is_studio_clean: int = 0,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict[str, Any] = {
        "raw_f0_hz": raw_f0.astype(np.float32),
        "fcpe_conf": raw_conf.astype(np.float32),
        "target_f0_hz": tgt_f0.astype(np.float32),
        "note_boundaries": bounds.astype(np.float32),
        "note_center_midi": centers.astype(np.float32),
        "bgm_chroma": chroma.astype(np.float32),
        "log_rms_norm": log_rms.astype(np.float32),
        "sibilant_prob": sib.astype(np.float32),
        "singer_p75_midi": np.array([float(p75)], dtype=np.float32),
        "is_studio_clean": np.array([int(is_studio_clean)], dtype=np.int32),
    }
    if ref_f0 is not None and ref_conf is not None:
        kwargs["ref_f0_hz"] = ref_f0.astype(np.float32)
        kwargs["ref_conf"] = ref_conf.astype(np.float32)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tmp, **kwargs)
    tmp.replace(path)
    return path


def _save_stage2_npz(
    path: Path,
    raw_f0: np.ndarray,
    conf: np.ndarray,
    chroma: np.ndarray,
    log_rms: np.ndarray,
    sib: np.ndarray,
    p75: float,
    is_studio_clean: int,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(
        tmp,
        raw_f0_hz=raw_f0.astype(np.float32),
        fcpe_conf=conf.astype(np.float32),
        bgm_chroma=chroma.astype(np.float32),
        log_rms_norm=log_rms.astype(np.float32),
        sibilant_prob=sib.astype(np.float32),
        singer_p75_midi=np.array([float(p75)], dtype=np.float32),
        is_studio_clean=np.array([int(is_studio_clean)], dtype=np.int32),
    )
    tmp.replace(path)
    return path


def _align_1d_np(arr: np.ndarray, target_len: int) -> np.ndarray:
    if arr.shape[0] == target_len:
        return arr
    if arr.shape[0] == 0:
        return np.zeros(target_len, dtype=np.float32)
    sx = np.linspace(0.0, 1.0, arr.shape[0], dtype=np.float32)
    dx = np.linspace(0.0, 1.0, target_len, dtype=np.float32)
    return np.interp(dx, sx, arr.astype(np.float32)).astype(np.float32)


def align_gtsinger_ref_by_phonemes(
    ref_f0: np.ndarray,
    ref_conf: np.ndarray,
    src_item: dict[str, Any],
    ref_item: dict[str, Any],
    target_frames: int,
    frame_rate_hz: float = 100.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Piecewise-linearly warp reference vocal F0/conf onto source timing via GTSinger `ph_durs`."""
    rf0 = np.asarray(ref_f0, dtype=np.float32)
    rconf = np.asarray(ref_conf, dtype=np.float32)
    if target_frames <= 0 or rf0.shape[0] == 0 or rconf.shape[0] == 0:
        return np.zeros(max(0, target_frames), dtype=np.float32), np.zeros(
            max(0, target_frames), dtype=np.float32
        )

    raw_sd = src_item.get("ph_durs") or []
    raw_rd = ref_item.get("ph_durs") or []
    if len(raw_sd) == 0 or len(raw_sd) != len(raw_rd):
        return _align_1d_np(rf0, target_frames), _align_1d_np(rconf, target_frames)

    src_ph = src_item.get("ph") or []
    ref_ph = ref_item.get("ph") or []
    if len(src_ph) == len(raw_sd) and len(ref_ph) == len(raw_rd):
        matches = sum(1 for a, b in zip(src_ph, ref_ph) if str(a) == str(b))
        if matches < int(0.8 * len(raw_sd)):
            return _align_1d_np(rf0, target_frames), _align_1d_np(rconf, target_frames)

    try:
        sd = np.asarray([max(0.0, float(x)) for x in raw_sd], dtype=np.float64)
        rd = np.asarray([max(0.0, float(x)) for x in raw_rd], dtype=np.float64)
    except (TypeError, ValueError):
        return _align_1d_np(rf0, target_frames), _align_1d_np(rconf, target_frames)

    if float(sd.sum()) <= 1e-4 or float(rd.sum()) <= 1e-4:
        return _align_1d_np(rf0, target_frames), _align_1d_np(rconf, target_frames)

    src_knots = np.concatenate(([0.0], np.cumsum(sd))) * float(frame_rate_hz)
    ref_knots = np.concatenate(([0.0], np.cumsum(rd))) * float(frame_rate_hz)

    # Deduplicate non-increasing knots so np.interp is strictly monotone
    keep = np.concatenate(([True], np.diff(src_knots) > 1e-6))
    src_knots = src_knots[keep]
    ref_knots = ref_knots[keep]
    if src_knots.shape[0] < 2:
        return _align_1d_np(rf0, target_frames), _align_1d_np(rconf, target_frames)

    dst_idx = np.arange(target_frames, dtype=np.float64)
    mapped_ref_pos = np.interp(dst_idx, src_knots, ref_knots)
    mapped_ref_pos = np.clip(mapped_ref_pos, 0.0, float(rf0.shape[0] - 1))

    # Avoid smearing 0 Hz across voiced/unvoiced boundaries by interpolating log-Hz on voiced samples
    ref_grid = np.arange(rf0.shape[0], dtype=np.float64)
    out_conf = np.interp(mapped_ref_pos, ref_grid, rconf.astype(np.float64)).astype(np.float32)

    i0 = np.floor(mapped_ref_pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, rf0.shape[0] - 1)
    frac = (mapped_ref_pos - i0).astype(np.float32)
    f0_0 = rf0[i0]
    f0_1 = rf0[i1]
    both_voiced = (f0_0 > 0.0) & (f0_1 > 0.0)
    out_f0 = np.where(
        both_voiced,
        np.exp(
            (1.0 - frac) * np.log(np.maximum(f0_0, 1e-3))
            + frac * np.log(np.maximum(f0_1, 1e-3))
        ),
        np.where(frac < 0.5, f0_0, f0_1),
    ).astype(np.float32)
    out_f0 = np.where(out_conf >= 0.35, out_f0, 0.0).astype(np.float32)
    out_conf = np.where(out_f0 > 0.0, out_conf, 0.0).astype(np.float32)
    return out_f0, out_conf


def stream_gtsinger_corpus(
    output_dir: Path,
    corruptor: WaveformPitchCorruptor,
    bank: RealResidualBank,
    syncer: TarPackSyncer,
    *,
    base_url: str = GTSINGER_BASE_URL,
    lang_weights: Sequence[tuple[str, float]] = GTSINGER_LANG_WEIGHTS,
    max_utterances: int = 1600,
    ref_pair_prob: float = 0.35,
    max_workers: int = 8,
    seed: int = 42,
) -> dict[str, int]:
    """Stream multilingual 48 kHz dry studio singing directly from HuggingFace GTSinger."""
    rng = random.Random(seed)
    stats = {"train": 0, "val": 0, "skipped_done": 0, "failed": 0, "ref_paired": 0}
    if max_utterances <= 0:
        return stats

    meta_cache = output_dir / "_gtsinger_meta"
    meta_cache.mkdir(parents=True, exist_ok=True)
    selected: list[tuple[str, dict[str, Any], dict[str, Any] | None]] = []

    for lang, weight in lang_weights:
        quota = max(1, int(round(max_utterances * float(weight))))
        meta_url = f"{base_url}/processed/{urllib.parse.quote(lang)}/metadata.json"
        meta_file = meta_cache / f"{lang}_metadata.json"
        if not meta_file.is_file():
            raw_meta = _fetch_bytes_with_backoff(meta_url, max_attempts=4, timeout=90)
            if raw_meta is None:
                print(f"[gtsinger] WARNING: failed fetching {lang} metadata.json", flush=True)
                continue
            meta_file.write_bytes(raw_meta)
        try:
            entries = json.loads(meta_file.read_text(encoding="utf-8"))
        except Exception as exc:
            print(f"[gtsinger] WARNING: bad metadata JSON for {lang}: {exc}", flush=True)
            continue
        meta_file.unlink(missing_ok=True)

        # Index Control_Group counterparts by (singer, song, idx) for real reference pairs
        control_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        cands: list[dict[str, Any]] = []
        for item in entries:
            wav_fn = str(item.get("wav_fn", "")).strip()
            if not wav_fn or "speech" in wav_fn.lower():
                continue
            if str(item.get("singing_method", "")).lower() == "speech":
                continue
            durs = item.get("ph_durs") or []
            tot_dur = float(sum(float(x) for x in durs)) if durs else 0.0
            if tot_dur < 2.2:
                continue
            parts = wav_fn.split("/")
            singer = str(item.get("singer") or (parts[1] if len(parts) > 1 else "unk"))
            song = parts[3] if len(parts) > 3 else Path(wav_fn).parent.name
            item_stem = Path(wav_fn).stem
            if "control_group" in wav_fn.lower():
                control_map[(singer, song, item_stem)] = item
            cands.append(item)

        rng.shuffle(cands)
        picked = 0
        for item in cands:
            if picked >= quota:
                break
            wav_fn = str(item["wav_fn"])
            uid = "gt_" + hashlib.sha1(wav_fn.encode("utf-8")).hexdigest()[:14]
            if uid in syncer.done_ids:
                stats["skipped_done"] += 1
                continue
            parts = wav_fn.split("/")
            singer = str(item.get("singer") or (parts[1] if len(parts) > 1 else "unk"))
            song = parts[3] if len(parts) > 3 else Path(wav_fn).parent.name
            item_stem = Path(wav_fn).stem
            ref_item = None
            if "control_group" not in wav_fn.lower() and rng.random() < ref_pair_prob:
                ref_item = control_map.get((singer, song, item_stem))
            selected.append((lang, item, ref_item))
            picked += 1

    shutil.rmtree(meta_cache, ignore_errors=True)
    print(f"[gtsinger] selected {len(selected)} utterances across {len(lang_weights)} languages", flush=True)

    def _download_pair(
        task: tuple[str, dict[str, Any], dict[str, Any] | None],
    ) -> tuple[str, dict[str, Any], dict[str, Any] | None, torch.Tensor | None, torch.Tensor | None]:
        lang, item, ref_item = task
        wf = str(item["wav_fn"])
        enc = "/".join(urllib.parse.quote(seg) for seg in wf.split("/"))
        raw = _fetch_bytes_with_backoff(f"{base_url}/{enc}")
        wav = _decode_audio_bytes_48k_mono(raw) if raw is not None else None
        ref_wav = None
        if wav is not None and ref_item is not None:
            rf = str(ref_item["wav_fn"])
            renc = "/".join(urllib.parse.quote(seg) for seg in rf.split("/"))
            rraw = _fetch_bytes_with_backoff(f"{base_url}/{renc}")
            if rraw is not None:
                ref_wav = _decode_audio_bytes_48k_mono(rraw)
        return lang, item, ref_item, wav, ref_wav

    processed = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
        for lang, item, ref_item, wav, ref_wav in pool.map(_download_pair, selected):
            if wav is None:
                stats["failed"] += 1
                continue
            wav_fn = str(item["wav_fn"])
            uid = "gt_" + hashlib.sha1(wav_fn.encode("utf-8")).hexdigest()[:14]
            parts = wav_fn.split("/")
            singer = str(item.get("singer") or (parts[1] if len(parts) > 1 else "unk"))
            song = parts[3] if len(parts) > 3 else Path(wav_fn).parent.name
            split = "stage1_val" if _deterministic_is_val(f"{lang}#{singer}#{song}") else "stage1_train"

            n_frames = max(1, int(round(wav.shape[0] / 480.0)))
            notes = parse_gtsinger_notes(item, n_frames=n_frames)
            if not notes:
                stats["failed"] += 1
                continue

            tgt_f0, tgt_conf = corruptor.track_f0(wav, n_frames)
            tgt_midi = hz_to_midi(tgt_f0).numpy()
            voiced_mask = (tgt_conf.numpy() >= 0.35) & (tgt_midi > 0.0)
            vm_vals = tgt_midi[tgt_midi > 0.0]
            p75 = float(np.percentile(vm_vals, 75)) if vm_vals.size else 64.0

            # Bootstrap residual bank on real studio singing (never touches vocadito!)
            if split == "stage1_train" and len(bank) < 4000:
                bank.ingest_utterance(tgt_midi, voiced_mask.astype(np.float32), notes)

            _, err_cents = bank.sample_structured_pitch_error(
                tgt_midi,
                notes,
                singer_p75_midi=p75,
                scale=rng.uniform(0.75, 1.30),
                rng=rng,
            )

            degraded_wav, raw_f0, raw_conf = corruptor.corrupt_and_observe(
                wav,
                torch.from_numpy(err_cents),
                wet_mix=rng.uniform(0.0, 0.14),
                noise_snr_db=rng.uniform(38.0, 56.0),
                rt60_s=rng.uniform(0.12, 0.38),
                seed=seed + processed,
            )
            log_rms, sib = compute_rms_and_sibilance(degraded_wav, 48000, 480, n_frames)
            bounds, centers = build_boundary_and_center_targets(n_frames, notes)
            chroma = synthesize_chord_chroma_from_midi(
                torch.from_numpy(centers), torch.from_numpy(centers > 0.0)
            )

            ref_f0_np = None
            ref_conf_np = None
            if ref_wav is not None:
                rf_n = max(1, int(round(ref_wav.shape[0] / 480.0)))
                rf0, rconf = corruptor.track_f0(ref_wav, rf_n)
                if ref_item is not None:
                    ref_f0_np, ref_conf_np = align_gtsinger_ref_by_phonemes(
                        rf0.numpy(), rconf.numpy(), item, ref_item, n_frames
                    )
                else:
                    ref_f0_np = _align_1d_np(rf0.numpy(), n_frames)
                    ref_conf_np = _align_1d_np(rconf.numpy(), n_frames)
                stats["ref_paired"] += 1

            out_path = output_dir / split / f"{uid}.npz"
            _save_stage1_npz(
                out_path,
                raw_f0.numpy(),
                raw_conf.numpy(),
                tgt_f0.numpy(),
                bounds,
                centers,
                chroma.numpy(),
                log_rms.numpy(),
                sib.numpy(),
                p75,
                ref_f0=ref_f0_np,
                ref_conf=ref_conf_np,
            )
            syncer.record_written(split, out_path, item_id=uid)
            if split == "stage1_val":
                stats["val"] += 1
            else:
                stats["train"] += 1
            processed += 1
            if processed % 100 == 0:
                print(
                    f"[gtsinger] progress={processed}/{len(selected)} "
                    f"train={stats['train']} val={stats['val']} bank={len(bank)}",
                    flush=True,
                )

    return stats


def _extract_mono_f32_from_i16(entry: dict[str, Any], keys: Sequence[str]) -> torch.Tensor | None:
    for k in keys:
        t = entry.get(k)
        if t is None:
            continue
        x = t.to(torch.float32) * (1.0 / 32767.0)
        if x.ndim == 2:
            x = x.mean(dim=0)
        if x.numel() >= 48000:
            return x.contiguous()
    return None


def _is_excluded_uid(uid: str, prefixes: Sequence[str]) -> bool:
    u_low = uid.lower()
    return any(u_low.startswith(p.lower()) for p in prefixes if p)


def _pad_batch_waveforms(wavs: list[torch.Tensor]) -> tuple[torch.Tensor, list[int]]:
    lens = [int(w.shape[0]) for w in wavs]
    max_len = max(lens)
    batch = torch.zeros((len(wavs), max_len), dtype=torch.float32)
    for i, w in enumerate(wavs):
        batch[i, : w.shape[0]] = w
    return batch, lens


def _process_pt_window_batch(
    batch_items: list[dict[str, Any]],
    output_dir: Path,
    corruptor: WaveformPitchCorruptor,
    bank: RealResidualBank,
    syncer: TarPackSyncer,
    stats: dict[str, int],
    rng: random.Random,
    seed: int,
    *,
    is_val_file: bool,
    max_pseudo_stage1: int,
    max_pseudo_stage2: int,
    max_stage2_anchors: int = 400,
) -> None:
    if not batch_items:
        return
    voc_wavs = [it["voc"] for it in batch_items]
    padded, lens = _pad_batch_waveforms(voc_wavs)
    max_frames = max(1, int(round(padded.shape[1] / 480.0)))
    f0_batch, conf_batch = corruptor.track_f0_batch(padded, max_frames)

    for i, it in enumerate(batch_items):
        uid_key = it["key"]
        if uid_key in syncer.done_ids:
            stats["skipped_done"] += 1
            continue
        voc = it["voc"]
        bgm = it["bgm"]
        tier = it["tier"]
        n_frames = max(1, int(round(lens[i] / 480.0)))
        tgt_f0 = f0_batch[i, :n_frames].clone()
        tgt_conf = conf_batch[i, :n_frames].clone()
        tgt_midi = hz_to_midi(tgt_f0).numpy()
        vm = (tgt_conf.numpy() >= 0.35) & (tgt_midi > 0.0)
        if int(vm.sum()) < 24:
            stats["skipped_silent"] += 1
            continue

        chroma_t = extract_chroma_12d(bgm, 48000, 480, n_frames=n_frames)
        chroma_np = chroma_t.numpy()
        log_rms_c, sib_c = compute_rms_and_sibilance(voc, 48000, 480, n_frames)
        notes = segment_notes_from_f0(
            tgt_midi,
            vm.astype(np.float32),
            log_rms_norm=log_rms_c.numpy(),
            sibilant_prob=sib_c.numpy(),
        )
        bounds, centers = build_boundary_and_center_targets(n_frames, notes)
        voiced_midi = tgt_midi[vm]
        p75 = float(np.percentile(voiced_midi, 75)) if voiced_midi.size else 64.0

        # Mine realistic human pitch residuals from real vocal stems/pseudo windows
        if not is_val_file and tier != "true_stem" and notes and len(bank) < 6000:
            errs = []
            for seg in notes:
                sub = tgt_midi[seg.start_frame : seg.end_frame]
                sub_v = vm[seg.start_frame : seg.end_frame]
                if int(sub_v.sum()) >= 4:
                    errs.append(float(np.median(np.abs((sub[sub_v] - seg.pitch_midi) * 100.0))))
            if errs and 10.0 <= float(np.median(errs)) <= 150.0:
                bank.ingest_utterance(tgt_midi, vm.astype(np.float32), notes)

        if is_val_file:
            # Write clean studio eval track (zero harm gate) + corrupted stage1_val pair
            eval_p = output_dir / "studio_clean_eval" / f"{uid_key}.npz"
            _save_stage2_npz(
                eval_p,
                tgt_f0.numpy(),
                tgt_conf.numpy(),
                chroma_np,
                log_rms_c.numpy(),
                sib_c.numpy(),
                p75,
                is_studio_clean=1,
            )
            syncer.record_written("studio_clean_eval", eval_p)
            stats["studio_clean_eval"] += 1

            _, err_c = (
                bank.sample_structured_pitch_error(
                    tgt_midi, notes, singer_p75_midi=p75, scale=1.0, rng=rng
                )
                if notes
                else (tgt_midi, np.zeros(n_frames, dtype=np.float32))
            )
            deg, raw_f0, raw_conf = corruptor.corrupt_and_observe(
                voc,
                torch.from_numpy(err_c),
                bgm_48k=bgm,
                wet_mix=0.06,
                bleed_snr_db=32.0,
                noise_snr_db=46.0,
                seed=seed + i,
            )
            log_rms_d, sib_d = compute_rms_and_sibilance(deg, 48000, 480, n_frames)
            vp = output_dir / "stage1_val" / f"{uid_key}.npz"
            _save_stage1_npz(
                vp,
                raw_f0.numpy(),
                raw_conf.numpy(),
                tgt_f0.numpy(),
                bounds,
                centers,
                chroma_np,
                log_rms_d.numpy(),
                sib_d.numpy(),
                p75,
            )
            syncer.record_written("stage1_val", vp, item_id=uid_key)
            stats["stage1_val"] += 1
            continue

        if tier in ("true_stem", "studio_fx"):
            # True stems & studio FX go to Stage 1 (paired + real BGM bleed) AND capped Stage 2 zero-harm anchors
            is_val_split = (tier == "true_stem") and _deterministic_is_val(it["track_uid"])
            split = "stage1_val" if is_val_split else "stage1_train"
            _, err_c = (
                bank.sample_structured_pitch_error(
                    tgt_midi,
                    notes,
                    singer_p75_midi=p75,
                    scale=rng.uniform(0.75, 1.30),
                    rng=rng,
                )
                if notes
                else (tgt_midi, np.zeros(n_frames, dtype=np.float32))
            )
            deg, raw_f0, raw_conf = corruptor.corrupt_and_observe(
                voc,
                torch.from_numpy(err_c),
                bgm_48k=bgm,
                wet_mix=rng.uniform(0.0, 0.12),
                bleed_snr_db=rng.uniform(26.0, 40.0),
                noise_snr_db=rng.uniform(40.0, 56.0),
                seed=seed + i + stats["stage1_train"],
            )
            log_rms_d, sib_d = compute_rms_and_sibilance(deg, 48000, 480, n_frames)
            sp = output_dir / split / f"{uid_key}.npz"
            _save_stage1_npz(
                sp,
                raw_f0.numpy(),
                raw_conf.numpy(),
                tgt_f0.numpy(),
                bounds,
                centers,
                chroma_np,
                log_rms_d.numpy(),
                sib_d.numpy(),
                p75,
            )
            syncer.record_written(split, sp, item_id=uid_key)
            stats[split] += 1

            if is_val_split:
                ep = output_dir / "studio_clean_eval" / f"{uid_key}.npz"
                _save_stage2_npz(
                    ep, tgt_f0.numpy(), tgt_conf.numpy(), chroma_np, log_rms_c.numpy(), sib_c.numpy(), p75, 1
                )
                syncer.record_written("studio_clean_eval", ep)
                stats["studio_clean_eval"] += 1
            elif stats["stage2_anchors"] < max_stage2_anchors:
                s2p = output_dir / "stage2" / f"{uid_key}_id.npz"
                _save_stage2_npz(
                    s2p, tgt_f0.numpy(), tgt_conf.numpy(), chroma_np, log_rms_c.numpy(), sib_c.numpy(), p75, 1
                )
                syncer.record_written("stage2", s2p)
                stats["stage2_anchors"] += 1
            continue

        # Pseudo-separated real singing: purity router splits top pure -> Stage 1, out-of-tune -> Stage 2
        purity = score_vocal_intonation_purity(tgt_midi, vm.astype(np.float32), chroma_np)
        mean_conf = float(np.mean(tgt_conf.numpy()[vm]))
        is_pure = (
            purity["voiced_ratio"] >= 0.35
            and purity["median_off_scale_cents"] <= 14.0
            and purity["median_semitone_dev_cents"] <= 16.0
            and mean_conf >= 0.65
        )
        is_detuned = (
            purity["voiced_ratio"] >= 0.35
            and 20.0 <= purity["median_off_scale_cents"] <= 85.0
        )

        if is_pure and stats["pseudo_stage1"] < max_pseudo_stage1:
            _, err_c = (
                bank.sample_structured_pitch_error(
                    tgt_midi,
                    notes,
                    singer_p75_midi=p75,
                    scale=rng.uniform(0.75, 1.30),
                    rng=rng,
                )
                if notes
                else (tgt_midi, np.zeros(n_frames, dtype=np.float32))
            )
            deg, raw_f0, raw_conf = corruptor.corrupt_and_observe(
                voc,
                torch.from_numpy(err_c),
                bgm_48k=bgm,
                wet_mix=rng.uniform(0.0, 0.12),
                bleed_snr_db=rng.uniform(26.0, 42.0),
                noise_snr_db=rng.uniform(40.0, 56.0),
                seed=seed + i + stats["pseudo_stage1"],
            )
            log_rms_d, sib_d = compute_rms_and_sibilance(deg, 48000, 480, n_frames)
            sp = output_dir / "stage1_train" / f"{uid_key}.npz"
            _save_stage1_npz(
                sp,
                raw_f0.numpy(),
                raw_conf.numpy(),
                tgt_f0.numpy(),
                bounds,
                centers,
                chroma_np,
                log_rms_d.numpy(),
                sib_d.numpy(),
                p75,
            )
            syncer.record_written("stage1_train", sp, item_id=uid_key)
            stats["stage1_train"] += 1
            stats["pseudo_stage1"] += 1
        elif is_detuned and stats["pseudo_stage2"] < max_pseudo_stage2:
            s2p = output_dir / "stage2" / f"{uid_key}.npz"
            _save_stage2_npz(
                s2p, tgt_f0.numpy(), tgt_conf.numpy(), chroma_np, log_rms_c.numpy(), sib_c.numpy(), p75, 0
            )
            syncer.record_written("stage2", s2p, item_id=uid_key)
            stats["stage2"] += 1
            stats["pseudo_stage2"] += 1
        else:
            syncer.done_ids.add(uid_key)
            stats["pseudo_filtered_out"] += 1


def mine_multitrack_pt_shards(
    output_dir: Path,
    corruptor: WaveformPitchCorruptor,
    bank: RealResidualBank,
    syncer: TarPackSyncer,
    *,
    pt_shards_dirs: Sequence[Path],
    val_pt_path: Path | None = None,
    exclude_uid_prefixes: Sequence[str] = ("gtsinger/",),
    max_pseudo_windows_scan: int = 4500,
    max_pseudo_stage1: int = 800,
    max_pseudo_stage2: int = 1200,
    max_stage2_anchors: int = 400,
    batch_size: int = 16,
    seed: int = 42,
) -> dict[str, int]:
    """Mine real 48 kHz multitrack `.pt` shards into Stage 1, Stage 2, and clean eval splits."""
    rng = random.Random(seed)
    stats = {
        "shards_scanned": 0,
        "excluded_prefix": 0,
        "skipped_done": 0,
        "skipped_silent": 0,
        "stage1_train": 0,
        "stage1_val": 0,
        "stage2": 0,
        "stage2_anchors": 0,
        "studio_clean_eval": 0,
        "pseudo_scanned": 0,
        "pseudo_stage1": 0,
        "pseudo_stage2": 0,
        "pseudo_filtered_out": 0,
    }

    # 1. Process explicit held-out studio validation file first (if provided)
    if val_pt_path is not None and val_pt_path.is_file():
        payload = torch.load(str(val_pt_path), map_location="cpu", weights_only=False)
        windows = payload.get("windows", payload if isinstance(payload, list) else [])
        batch: list[dict[str, Any]] = []
        for wi, w in enumerate(windows):
            if not isinstance(w, dict):
                continue
            uid = str(w.get("track_uid", f"val_{wi}"))
            if _is_excluded_uid(uid, exclude_uid_prefixes):
                stats["excluded_prefix"] += 1
                continue
            voc = _extract_mono_f32_from_i16(w, ("voc_clean_i16", "voc_raw_dry_i16", "voc_df3_i16"))
            bgm = _extract_mono_f32_from_i16(w, ("bgm_i16",))
            if voc is None or bgm is None:
                continue
            key = "mtval_" + hashlib.sha1(f"{uid}:{wi}".encode("utf-8")).hexdigest()[:12]
            batch.append({"key": key, "track_uid": uid, "tier": "true_stem", "voc": voc, "bgm": bgm})
            if len(batch) >= batch_size:
                _process_pt_window_batch(
                    batch,
                    output_dir,
                    corruptor,
                    bank,
                    syncer,
                    stats,
                    rng,
                    seed + wi,
                    is_val_file=True,
                    max_pseudo_stage1=max_pseudo_stage1,
                    max_pseudo_stage2=max_pseudo_stage2,
                    max_stage2_anchors=max_stage2_anchors,
                )
                batch.clear()
        if batch:
            _process_pt_window_batch(
                batch,
                output_dir,
                corruptor,
                bank,
                syncer,
                stats,
                rng,
                seed + 9999,
                is_val_file=True,
                max_pseudo_stage1=max_pseudo_stage1,
                max_pseudo_stage2=max_pseudo_stage2,
                max_stage2_anchors=max_stage2_anchors,
            )

    # 2. Pick first existing candidate shards directory
    shard_files: list[Path] = []
    for cand in pt_shards_dirs:
        p = Path(cand)
        if p.is_dir():
            found = sorted(p.glob("shard_*.pt"))
            if found:
                shard_files = found
                break

    if not shard_files:
        print("[multitrack] no shard_*.pt files found in candidate dirs; skipping.", flush=True)
        return stats

    print(f"[multitrack] scanning {len(shard_files)} .pt shards...", flush=True)
    batch = []
    for sp in shard_files:
        stats["shards_scanned"] += 1
        try:
            payload = torch.load(str(sp), map_location="cpu", weights_only=False)
        except Exception as exc:
            print(f"[multitrack] WARNING: failed loading {sp.name}: {exc}", flush=True)
            continue
        windows = payload.get("windows", payload if isinstance(payload, list) else [])
        for wi, w in enumerate(windows):
            if not isinstance(w, dict):
                continue
            uid = str(w.get("track_uid", f"{sp.stem}_{wi}"))
            if _is_excluded_uid(uid, exclude_uid_prefixes):
                stats["excluded_prefix"] += 1
                continue
            tier = str(w.get("source_tier", "pseudo_mono"))
            is_true = (int(w.get("is_true_stem", 0)) == 1) or (tier == "true_stem")
            eff_tier = "true_stem" if is_true else tier
            if eff_tier not in ("true_stem", "studio_fx"):
                if stats["pseudo_scanned"] >= max_pseudo_windows_scan:
                    continue
                if stats["pseudo_stage1"] >= max_pseudo_stage1 and stats["pseudo_stage2"] >= max_pseudo_stage2:
                    continue
                stats["pseudo_scanned"] += 1

            voc = _extract_mono_f32_from_i16(w, ("voc_df3_i16", "voc_clean_i16", "voc_raw_dry_i16"))
            bgm = _extract_mono_f32_from_i16(w, ("bgm_i16",))
            if voc is None or bgm is None:
                continue
            key = "mt_" + hashlib.sha1(f"{sp.stem}:{uid}:{wi}".encode("utf-8")).hexdigest()[:12]
            if key in syncer.done_ids:
                stats["skipped_done"] += 1
                continue
            batch.append({"key": key, "track_uid": uid, "tier": eff_tier, "voc": voc, "bgm": bgm})
            if len(batch) >= batch_size:
                _process_pt_window_batch(
                    batch,
                    output_dir,
                    corruptor,
                    bank,
                    syncer,
                    stats,
                    rng,
                    seed + stats["shards_scanned"] * 100 + wi,
                    is_val_file=False,
                    max_pseudo_stage1=max_pseudo_stage1,
                    max_pseudo_stage2=max_pseudo_stage2,
                    max_stage2_anchors=max_stage2_anchors,
                )
                batch.clear()
        if stats["shards_scanned"] % 15 == 0:
            print(
                f"[multitrack] shards={stats['shards_scanned']}/{len(shard_files)} "
                f"s1_tr={stats['stage1_train']} s1_val={stats['stage1_val']} "
                f"s2={stats['stage2']}+{stats['stage2_anchors']} bank={len(bank)}",
                flush=True,
            )

    if batch:
        _process_pt_window_batch(
            batch,
            output_dir,
            corruptor,
            bank,
            syncer,
            stats,
            rng,
            seed + 77777,
            is_val_file=False,
            max_pseudo_stage1=max_pseudo_stage1,
            max_pseudo_stage2=max_pseudo_stage2,
            max_stage2_anchors=max_stage2_anchors,
        )
    return stats
