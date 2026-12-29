#!/usr/bin/env python3
"""Streaming 4-layer De-Sim 100 Hz feature & residual-bank builder (< 1.5 GB output)."""

from __future__ import annotations

import argparse
import json
import random
import shutil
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
from voxtune.features import compute_rms_and_sibilance, hz_to_midi
from voxtune.residual_bank import (
    NoteSegment,
    RealResidualBank,
    download_vocadito,
    parse_vocadito_f0_csv,
    parse_vocadito_notes_csv,
)
from voxtune.streaming_sources import (
    TarPackSyncer,
    mine_multitrack_pt_shards,
    stream_gtsinger_corpus,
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
    *,
    stream_gtsinger: bool = False,
    max_gtsinger_utterances: int = 1600,
    multitrack_pt_dirs: list[Path] | None = None,
    multitrack_val_pt: Path | None = None,
    exclude_uid_prefixes: list[str] | None = None,
    drive_backup_dir: Path | None = None,
    disallow_synthetic_fallback: bool = False,
    strict_vocadito_holdout: bool | None = None,
    max_pseudo_windows_scan: int = 4500,
    max_pseudo_stage1: int = 800,
    max_pseudo_stage2: int = 1200,
    batch_size: int = 16,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stage1_train_dir = output_dir / "stage1_train"
    stage1_val_dir = output_dir / "stage1_val"
    stage2_dir = output_dir / "stage2"
    clean_eval_dir = output_dir / "studio_clean_eval"
    for d in (stage1_train_dir, stage1_val_dir, stage2_dir, clean_eval_dir):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    production_mode = bool(stream_gtsinger or multitrack_pt_dirs)
    if strict_vocadito_holdout is None:
        strict_vocadito_holdout = production_mode

    syncer = TarPackSyncer(local_root=output_dir, backup_dir=drive_backup_dir, pack_size=400)
    restored_counts = syncer.restore_from_backup()
    if sum(restored_counts.values()) > 0:
        print(f"[corpus] restored from backup: {restored_counts}", flush=True)

    bank_path = output_dir / "residual_bank.npz"
    backup_bank_path = (drive_backup_dir / "residual_bank.npz") if drive_backup_dir is not None else None
    if not bank_path.is_file() and backup_bank_path is not None and backup_bank_path.is_file():
        shutil.copy2(backup_bank_path, bank_path)

    if download_voc and vocadito_root is None:
        vocadito_root = download_vocadito(output_dir / "vocadito_raw")

    if bank_path.is_file():
        bank = RealResidualBank.load(bank_path)
    elif (not strict_vocadito_holdout) and vocadito_root is not None and vocadito_root.exists():
        bank = build_residual_bank_from_vocadito(vocadito_root, bank_path)
    else:
        bank = RealResidualBank()

    corruptor = WaveformPitchCorruptor(sample_rate=48000, hop_length=480, use_fcpe=use_fcpe)
    gtsinger_stats: dict[str, int] = {}
    multitrack_stats: dict[str, int] = {}
    local_gt_written = 0

    # 1. Local pre-downloaded GTSinger directory (legacy / offline support)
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
            notes: list[NoteSegment] = []
            cursor = 0
            for p, d in zip(item.get("ep_pitches", []), item.get("ep_notedurs", [])):
                dur_fr = max(1, int(round(float(d) * 100.0)))
                if float(p) > 0:
                    notes.append(NoteSegment(cursor, min(n_frames, cursor + dur_fr), float(p)))
                cursor += dur_fr

            tgt_f0, tgt_conf = corruptor.track_f0(wav, n_frames)
            tgt_midi = hz_to_midi(tgt_f0).numpy()
            if len(bank) < 2000 and notes:
                bank.ingest_utterance(tgt_midi, (tgt_conf.numpy() >= 0.35).astype(np.float32), notes)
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

            out_p = stage1_train_dir / f"gt_{idx:05d}.npz"
            np.savez_compressed(
                out_p,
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
            syncer.record_written("stage1_train", out_p, item_id=f"local_gt_{idx:05d}")
            local_gt_written += 1

    # 2. Online HuggingFace GTSinger streamer (multilingual 48 kHz dry studio vocals)
    if stream_gtsinger:
        gtsinger_stats = stream_gtsinger_corpus(
            output_dir=output_dir,
            corruptor=corruptor,
            bank=bank,
            syncer=syncer,
            max_utterances=max_gtsinger_utterances,
            seed=seed,
        )
        if len(bank) > 0:
            bank.save(bank_path)
            if backup_bank_path is not None:
                tmp_b = backup_bank_path.with_suffix(".npz.tmp")
                shutil.copy2(bank_path, tmp_b)
                tmp_b.replace(backup_bank_path)

    # 3. Generic 48 kHz multitrack `.pt` shard mining (true stems + studio FX + purity-routed pseudo)
    if multitrack_pt_dirs:
        excl = exclude_uid_prefixes if exclude_uid_prefixes is not None else ["gtsinger/"]
        multitrack_stats = mine_multitrack_pt_shards(
            output_dir=output_dir,
            corruptor=corruptor,
            bank=bank,
            syncer=syncer,
            pt_shards_dirs=multitrack_pt_dirs,
            val_pt_path=multitrack_val_pt,
            exclude_uid_prefixes=excl,
            max_pseudo_windows_scan=max_pseudo_windows_scan,
            max_pseudo_stage1=max_pseudo_stage1,
            max_pseudo_stage2=max_pseudo_stage2,
            batch_size=batch_size,
            seed=seed + 1000,
        )

    if len(bank) > 0:
        bank.save(bank_path)
        if backup_bank_path is not None:
            tmp_b = backup_bank_path.with_suffix(".npz.tmp")
            shutil.copy2(bank_path, tmp_b)
            tmp_b.replace(backup_bank_path)

    syncer.flush_all()

    s1_train_count = len(list(stage1_train_dir.glob("*.npz")))
    s1_val_count = len(list(stage1_val_dir.glob("*.npz")))
    s2_count = len(list(stage2_dir.glob("*.npz")))
    clean_eval_count = len(list(clean_eval_dir.glob("*.npz")))

    if s1_train_count == 0:
        if disallow_synthetic_fallback:
            raise RuntimeError(
                "Zero real Stage 1 shards produced and --disallow-synthetic-fallback is set."
            )
        for i in range(synthetic_fallback):
            generate_synthetic_shard(
                stage1_train_dir / f"synth_{i:04d}.npz",
                n_frames=1000,
                seed=seed + i,
                residual_bank=bank if len(bank) > 0 else None,
            )
        s1_train_count = len(list(stage1_train_dir.glob("*.npz")))

    manifest = {
        "output_dir": str(output_dir),
        "stage1_shards": s1_train_count,
        "stage1_train_shards": s1_train_count,
        "stage1_val_shards": s1_val_count,
        "stage2_shards": s2_count,
        "studio_clean_eval_shards": clean_eval_count,
        "local_gtsinger_written": local_gt_written,
        "gtsinger_stream_stats": gtsinger_stats,
        "multitrack_stats": multitrack_stats,
        "strict_vocadito_holdout": strict_vocadito_holdout,
        "vocadito_root": str(vocadito_root) if vocadito_root is not None else None,
        "residual_bank_trajectories": len(bank),
        "residual_bank_path": str(bank_path) if bank_path.exists() else None,
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Build VoxTune 4-layer De-Sim corpus")
    parser.add_argument("--output", required=True)
    parser.add_argument("--gtsinger", default=None)
    parser.add_argument("--stream-gtsinger", action="store_true")
    parser.add_argument("--max-gtsinger-utterances", type=int, default=1600)
    parser.add_argument("--multitrack-pt-dir", action="append", default=[])
    parser.add_argument("--multitrack-val-pt", default=None)
    parser.add_argument("--exclude-uid-prefix", action="append", default=["gtsinger/"])
    parser.add_argument("--drive-backup-dir", default=None)
    parser.add_argument("--vocadito", default=None)
    parser.add_argument("--download-vocadito", action="store_true")
    parser.add_argument("--strict-vocadito-holdout", action="store_true", default=None)
    parser.add_argument("--disallow-synthetic-fallback", action="store_true")
    parser.add_argument("--use-fcpe", action="store_true")
    parser.add_argument("--max-utterances", type=int, default=500)
    parser.add_argument("--max-pseudo-windows-scan", type=int, default=4500)
    parser.add_argument("--max-pseudo-stage1", type=int, default=800)
    parser.add_argument("--max-pseudo-stage2", type=int, default=1200)
    parser.add_argument("--batch-size", type=int, default=16)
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
        stream_gtsinger=bool(args.stream_gtsinger),
        max_gtsinger_utterances=int(args.max_gtsinger_utterances),
        multitrack_pt_dirs=[Path(p) for p in args.multitrack_pt_dir] if args.multitrack_pt_dir else None,
        multitrack_val_pt=Path(args.multitrack_val_pt) if args.multitrack_val_pt else None,
        exclude_uid_prefixes=list(args.exclude_uid_prefix),
        drive_backup_dir=Path(args.drive_backup_dir) if args.drive_backup_dir else None,
        disallow_synthetic_fallback=bool(args.disallow_synthetic_fallback),
        strict_vocadito_holdout=args.strict_vocadito_holdout,
        max_pseudo_windows_scan=int(args.max_pseudo_windows_scan),
        max_pseudo_stage1=int(args.max_pseudo_stage1),
        max_pseudo_stage2=int(args.max_pseudo_stage2),
        batch_size=int(args.batch_size),
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
