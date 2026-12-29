#!/usr/bin/env python3
"""Streaming 4-layer De-Sim 100 Hz feature & residual-bank builder (< 1.5 GB output)."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from voxtune.acoustic_loop import WaveformPitchCorruptor
from voxtune.chroma import synthesize_chord_chroma_from_midi
from voxtune.dataset import (
    build_boundary_and_center_targets,
    generate_synthetic_shard,
    load_gtsinger_metadata,
)
from voxtune.features import compute_rms_and_sibilance, hz_to_midi, midi_to_hz
from voxtune.residual_bank import (
    NoteSegment,
    RealResidualBank,
    download_vocadito,
    parse_vocadito_f0_csv,
    parse_vocadito_notes_csv,
)


def build_residual_bank_from_vocadito(vocadito_root: Path, out_path: Path) -> RealResidualBank:
    bank = RealResidualBank()
    audio_dir = vocadito_root / "Audio"
    notes_dir = vocadito_root / "Annotations" / "Notes"
    f0_dir = vocadito_root / "Annotations" / "F0"
    if not audio_dir.exists():
        return bank

    for wav_path in sorted(audio_dir.glob("*.wav")):
        tid = wav_path.stem.replace("vocadito_", "")
        note_files = sorted(notes_dir.glob(f"vocadito_{tid}_notesA*.csv"))
        f0_file = f0_dir / f"vocadito_{tid}_f0.csv"
        if not note_files or not f0_file.exists():
            continue
        info = sf.info(str(wav_path))
        n_frames = max(1, int(round(info.duration * 100.0)))
        f0_hz, voiced = parse_vocadito_f0_csv(f0_file, n_frames)
        midi = hz_to_midi(torch.from_numpy(f0_hz)).numpy()
        notes = parse_vocadito_notes_csv(note_files[0])
        bank.ingest_utterance(midi, voiced, notes)

    bank.save(out_path)
    return bank


def build_corpus(
    output_dir: Path,
    gtsinger_root: Path | None = None,
    vocadito_root: Path | None = None,
    download_voc: bool = False,
    use_fcpe: bool = False,
    max_utterances: int = 500,
    synthetic_fallback: int = 16,
    seed: int = 42,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage1_dir = output_dir / "stage1"
    stage1_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    bank_path = output_dir / "residual_bank.npz"
    if download_voc and vocadito_root is None:
        vocadito_root = download_vocadito(output_dir / "vocadito_raw")

    if vocadito_root is not None and vocadito_root.exists():
        bank = build_residual_bank_from_vocadito(vocadito_root, bank_path)
    else:
        bank = RealResidualBank()

    corruptor = WaveformPitchCorruptor(sample_rate=48000, hop_length=480, use_fcpe=use_fcpe)
    shards_written = 0

    if gtsinger_root is not None and gtsinger_root.exists():
        entries = load_gtsinger_metadata(gtsinger_root)[:max_utterances]
        for idx, item in enumerate(entries):
            wav_path = Path(item["wav_path"])
            if not wav_path.exists():
                continue
            wav_np, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
            wav = torch.from_numpy(wav_np)
            if wav.ndim == 2:
                wav = wav.mean(dim=1)
            if sr != 48000:
                import torchaudio

                wav = torchaudio.functional.resample(wav, sr, 48000)

            n_frames = max(1, int(round(wav.shape[0] / 480.0)))
            # Build note segments from GTSinger metadata when available.
            notes: list[NoteSegment] = []
            cursor = 0
            for p, d in zip(item.get("ep_pitches", []), item.get("ep_notedurs", [])):
                dur_fr = max(1, int(round(float(d) * 100.0)))
                if float(p) > 0:
                    notes.append(NoteSegment(cursor, min(n_frames, cursor + dur_fr), float(p)))
                cursor += dur_fr

            tgt_f0, tgt_conf = corruptor.track_f0(wav, n_frames)
            tgt_midi = hz_to_midi(tgt_f0).numpy()
            if len(bank) > 0 and notes:
                _, err_cents = bank.transplant(tgt_midi, notes, scale=rng.uniform(0.6, 1.3), rng=rng)
            else:
                err_cents = np.zeros(n_frames, dtype=np.float32)

            degraded_wav, raw_f0, raw_conf = corruptor.corrupt_and_observe(
                wav,
                torch.from_numpy(err_cents),
                wet_mix=rng.uniform(0.0, 0.14),
                noise_snr_db=rng.uniform(38.0, 55.0),
                seed=seed + idx,
            )
            log_rms, sib = compute_rms_and_sibilance(degraded_wav, 48000, 480, n_frames)
            bounds, centers = build_boundary_and_center_targets(n_frames, notes)
            chroma = synthesize_chord_chroma_from_midi(
                torch.from_numpy(centers if notes else tgt_midi),
                torch.from_numpy((centers if notes else tgt_midi) > 0.0),
            )
            voiced_midi = tgt_midi[tgt_midi > 0.0]
            p75 = float(np.percentile(voiced_midi, 75)) if voiced_midi.size else 64.0

            np.savez_compressed(
                stage1_dir / f"gt_{idx:05d}.npz",
                raw_f0_hz=raw_f0.numpy(),
                fcpe_conf=raw_conf.numpy(),
                target_f0_hz=tgt_f0.numpy(),
                note_boundaries=bounds,
                note_center_midi=centers,
                bgm_chroma=chroma.numpy(),
                log_rms_norm=log_rms.numpy(),
                sibilant_prob=sib.numpy(),
                singer_p75_midi=np.array([p75], dtype=np.float32),
                is_studio_clean=np.array([0], dtype=np.int32),
            )
            shards_written += 1

    if shards_written == 0:
        for i in range(synthetic_fallback):
            generate_synthetic_shard(
                stage1_dir / f"synth_{i:04d}.npz",
                n_frames=1000,
                seed=seed + i,
                residual_bank=bank if len(bank) > 0 else None,
            )
            shards_written += 1

    manifest = {
        "output_dir": str(output_dir),
        "stage1_shards": shards_written,
        "residual_bank_trajectories": len(bank),
        "residual_bank_path": str(bank_path) if bank_path.exists() else None,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VoxTune 4-layer De-Sim corpus")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gtsinger", default=None)
    parser.add_argument("--vocadito", default=None)
    parser.add_argument("--download-vocadito", action="store_true")
    parser.add_argument("--use-fcpe", action="store_true")
    parser.add_argument("--max-utterances", type=int, default=500)
    parser.add_argument("--synthetic-fallback", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    manifest = build_corpus(
        output_dir=Path(args.output),
        gtsinger_root=Path(args.gtsinger) if args.gtsinger else None,
        vocadito_root=Path(args.vocadito) if args.vocadito else None,
        download_voc=args.download_vocadito,
        use_fcpe=args.use_fcpe,
        max_utterances=args.max_utterances,
        synthetic_fallback=args.synthetic_fallback,
        seed=args.seed,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
