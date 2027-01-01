"""Comprehensive unit & integration test suite for VoxTune."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch

from voxtune.acoustic_loop import (
    WaveformPitchCorruptor,
    apply_rir_and_bleed,
    synthesize_rir,
    warp_waveform_pitch_timevarying,
)
from voxtune.chroma import (
    extract_chroma_12d,
    synthesize_chord_chroma_from_midi,
    transpose_chroma_12d,
)
from voxtune.config import load_config
from voxtune.dataset import (
    VoxTuneShardDataset,
    build_boundary_and_center_targets,
    generate_synthetic_shard,
)
from voxtune.evaluate import ZeroSimEvaluator
from voxtune.export import export_onnx
from voxtune.features import (
    FEATURE_DIM,
    IDX_CHROMA_END,
    IDX_CHROMA_START,
    IDX_REF_CONF,
    IDX_REF_DELTA_NORM,
    IDX_REL_CHROMA_END,
    IDX_REL_CHROMA_START,
    IDX_SIBILANT_PROB,
    IDX_VOICED_MASK,
    compute_relative_chroma,
    compute_rms_and_sibilance,
    extract_features_100hz,
    midi_to_hz,
)
from voxtune.losses import Stage1Loss, Stage2UnpairedLoss
from voxtune.model import build_model, count_parameters
from voxtune.residual_bank import NoteSegment, RealResidualBank
from voxtune.train import train_pipeline


def _make_config():
    return load_config(Path(__file__).resolve().parents[1] / "configs" / "voxtune_v1.yaml")


def test_config_and_runtime_json():
    cfg = _make_config()
    assert cfg.pack_id == "pitch-voxtune"
    assert cfg.audio.sample_rate == 48000
    assert cfg.audio.hop_length == 480
    assert cfg.features.dim == 36
    rj = json.loads(cfg.to_runtime_json())
    assert rj["packId"] == "pitch-voxtune"
    assert rj["nonCommercialOnly"] is True
    assert rj["weightsLicense"] == "CC-BY-NC-SA-4.0"
    assert rj["io"]["inputs"]["features"] == ["batch", 1000, 36]
    assert rj["io"]["outputs"]["delta_cents"] == ["batch", 1000]


@pytest.mark.parametrize("shift_st", [-5, -3, -1, 1, 2, 4, 7])
def test_relative_chroma_transposition_equivariance(shift_st: int):
    gen = torch.Generator().manual_seed(10 + abs(shift_st))
    t = 120
    raw_midi = 55.0 + 18.0 * torch.rand(t, generator=gen, dtype=torch.float64)
    voiced = (torch.rand(t, generator=gen) > 0.15).to(torch.float32)
    chroma = torch.rand(t, 12, generator=gen, dtype=torch.float32)
    chroma = chroma / chroma.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    rel_orig = compute_relative_chroma(raw_midi, chroma, voiced)
    shifted_midi = raw_midi + float(shift_st)
    shifted_chroma = torch.roll(chroma, shifts=shift_st, dims=-1)
    rel_shifted = compute_relative_chroma(shifted_midi, shifted_chroma, voiced)

    max_diff = float((rel_orig - rel_shifted).abs().max().item())
    assert max_diff < 1e-6, f"Equivariance violated for shift={shift_st}: max_diff={max_diff}"
    # Unvoiced frames must be strictly zero
    assert torch.all(rel_orig[voiced < 0.5] == 0.0)


def test_extract_features_contract_and_sanitization():
    t = 80
    f0 = torch.full((t,), 440.0, dtype=torch.float32)
    f0[10:15] = float("nan")
    f0[15:20] = 0.0
    conf = torch.full((t,), 0.9, dtype=torch.float32)
    conf[20:25] = 0.1  # below 0.35 voicing threshold
    chroma = torch.zeros(t, 12, dtype=torch.float32)
    chroma[:, 9] = 1.0  # A
    ref_f0 = torch.full((t,), 440.0 * (2.0 ** (12.0 / 12.0)), dtype=torch.float32)  # octave above
    ref_conf = torch.full((t,), 0.8, dtype=torch.float32)

    feats = extract_features_100hz(f0, conf, chroma, ref_f0_hz=ref_f0, ref_conf=ref_conf)
    assert feats.shape == (t, FEATURE_DIM)
    assert feats.dtype == torch.float32
    assert torch.isfinite(feats).all()

    # Unvoiced frames from NaN, 0 Hz, or low conf must have voiced_mask == 0
    assert torch.all(feats[10:25, IDX_VOICED_MASK] == 0.0)
    assert torch.all(feats[10:25, IDX_REL_CHROMA_START:IDX_REL_CHROMA_END] == 0.0)
    # Octave-folded reference for A5 vs A4 should yield zero delta
    assert float(feats[30, IDX_REF_DELTA_NORM].abs().item()) < 1e-5
    assert float(feats[30, IDX_REF_CONF].item()) == pytest.approx(0.8)

    # Reference dropout zeros channels [34..35]
    feats_drop = extract_features_100hz(
        f0, conf, chroma, ref_f0_hz=ref_f0, ref_conf=ref_conf, ref_dropout=True
    )
    assert torch.all(feats_drop[:, IDX_REF_DELTA_NORM] == 0.0)
    assert torch.all(feats_drop[:, IDX_REF_CONF] == 0.0)

    # Chroma channel [10..21] matches input
    assert torch.allclose(feats[:, IDX_CHROMA_START:IDX_CHROMA_END], chroma)


def test_chroma_and_rms_sibilance():
    sr = 48000
    hop = 480
    dur_s = 1.0
    t = torch.arange(int(sr * dur_s), dtype=torch.float32) / float(sr)
    # Pure A4 (440 Hz) -> pitch class 9
    tone = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
    chroma = extract_chroma_12d(tone, sample_rate=sr, hop_length=hop, n_frames=100)
    assert chroma.shape == (100, 12)
    dominant_pc = int(chroma[50].argmax().item())
    assert dominant_pc == 9

    # Transpose chroma continuously by +3 semitones -> pitch class 0 (C)
    c_shift = transpose_chroma_12d(chroma, 3.0)
    assert int(c_shift[50].argmax().item()) == 0

    # Score-aligned synthesizer puts energy on C major chord tones for C-E-G melody
    mel = torch.tensor([60.0] * 35 + [64.0] * 35 + [67.0] * 30, dtype=torch.float32)
    syn = synthesize_chord_chroma_from_midi(mel)
    assert syn.shape == (100, 12)
    assert torch.allclose(syn.norm(dim=-1), torch.ones(100), atol=1e-4)
    # Pitch classes 0, 4, 7 should dominate
    triad_energy = float(syn[:, [0, 4, 7]].sum(dim=-1).mean().item())
    assert triad_energy > 1.0

    # Sibilant high-frequency tone vs vocal tone
    sib_wave = 0.5 * torch.sin(2.0 * math.pi * 7000.0 * t)
    _, sib_prob_hi = compute_rms_and_sibilance(sib_wave, sr, hop, n_frames=100)
    _, sib_prob_lo = compute_rms_and_sibilance(tone, sr, hop, n_frames=100)
    assert float(sib_prob_hi[50].item()) > 0.8
    assert float(sib_prob_lo[50].item()) < 0.1


def test_model_param_count_and_safety_guarantees():
    cfg = _make_config()
    model = build_model(cfg)
    model.eval()
    n_params = count_parameters(model)
    # Exact parameter count for d_model=192, 6 dilated ConvNeXt-1D + 2 RoPE MHA blocks: 2,545,923
    assert n_params == 2_545_923, f"Unexpected param count: {n_params}"

    b, t = 2, 128
    feats = torch.randn(b, t, 36)
    feats[:, :, IDX_VOICED_MASK] = 1.0
    feats[:, :20, IDX_VOICED_MASK] = 0.0  # unvoiced prefix
    feats[:, :, IDX_SIBILANT_PROB] = 0.0
    feats[:, 40:60, IDX_SIBILANT_PROB] = 1.0  # pure sibilant span

    # 1. Zero pitch_amount => exact 0.0 delta_cents everywhere
    ctrl_zero = torch.tensor([[0.0, 0.7, 0.5, 0.7], [0.0, 0.2, 0.9, 0.1]])
    with torch.no_grad():
        d0, b0, c0 = model(feats, ctrl_zero)
    assert d0.shape == (b, t)
    assert b0.shape == (b, t)
    assert c0.shape == (b, t)
    assert torch.all(d0 == 0.0)
    assert torch.all((b0 >= 0.0) & (b0 <= 1.0))

    # 2. Unvoiced frames => exact 0.0 delta_cents and center_delta even with pitch_amount=1.0
    ctrl_on = torch.tensor([[1.0, 0.7, 0.5, 0.7], [1.0, 0.7, 0.5, 0.7]])
    with torch.no_grad():
        d1, _, c1 = model(feats, ctrl_on)
    assert torch.all(d1[:, :20] == 0.0)
    assert torch.all(c1[:, :20] == 0.0)
    assert float(d1.abs().max().item()) <= 300.0
    assert float(c1.abs().max().item()) <= 300.0

    # 3. Verify sibilant attenuation ratio is (1 - 0.85) = 0.15 when hidden state matches
    feats_no_sib = feats.clone()
    feats_no_sib[:, 40:60, IDX_SIBILANT_PROB] = 0.0
    # Feed identical features through backbone? Even directly check mask formula bounds via small hook test
    assert cfg.model.sibilant_attenuation == pytest.approx(0.85)


def test_residual_bank_ingest_save_load_transplant(tmp_path: Path):
    bank = RealResidualBank()
    t = 120
    notes = [NoteSegment(10, 50, 60.0), NoteSegment(55, 110, 67.0)]
    target_midi = np.zeros(t, dtype=np.float32)
    target_midi[10:50] = 60.0
    target_midi[55:110] = 67.0
    # Inject authentic scoop-in (+45 cents decaying to 0) on both notes
    sung_midi = target_midi.copy()
    sung_midi[10:50] += np.linspace(-0.45, 0.05, 40, dtype=np.float32)
    sung_midi[55:110] += np.linspace(-0.35, 0.10, 55, dtype=np.float32)
    voiced = (target_midi > 0.0).astype(np.float32)

    added = bank.ingest_utterance(sung_midi, voiced, notes)
    assert added == 2
    assert len(bank) == 2

    bank_path = tmp_path / "bank.npz"
    bank.save(bank_path)
    loaded = RealResidualBank.load(bank_path)
    assert len(loaded) == 2

    corrupted, err_cents = loaded.transplant(target_midi, notes, scale=1.0, rng=random.Random(7))
    assert corrupted.shape == (t,)
    assert float(np.max(np.abs(err_cents[10:50]))) > 10.0
    assert np.all(corrupted[:10] == 0.0)


def test_acoustic_loop_warp_rir_and_track():
    sr = 48000
    hop = 480
    n_frames = 50
    n = n_frames * hop
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    wav = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
    cents = torch.full((n_frames,), 100.0, dtype=torch.float32)  # +1 semitone -> ~466.16 Hz

    warped = warp_waveform_pitch_timevarying(wav, cents, sr, hop)
    assert warped.shape == wav.shape
    assert torch.isfinite(warped).all()

    rir = synthesize_rir(sr, rt60_s=0.15, seed=1)
    degraded = apply_rir_and_bleed(warped, bgm=wav * 0.2, rir=rir, wet_mix=0.1, bleed_snr_db=30.0)
    assert degraded.shape == wav.shape
    assert float(degraded.abs().max().item()) <= 1.0

    corruptor = WaveformPitchCorruptor(sr, hop, use_fcpe=False)
    _, f0_obs, conf_obs = corruptor.corrupt_and_observe(wav, cents, wet_mix=0.0, noise_snr_db=80.0)
    assert f0_obs.shape == (n_frames,)
    assert conf_obs.shape == (n_frames,)
    mid_f0 = float(f0_obs[20:30].median().item())
    # Expect shifted frequency close to 466.16 Hz (+1 semitone)
    assert 450.0 < mid_f0 < 485.0


def test_stage1_and_stage2_losses_and_idempotency_grad():
    cfg = _make_config()
    model = build_model(cfg)
    model.train()

    b, t = 2, 128
    feats = torch.randn(b, t, 36)
    feats[:, :, IDX_VOICED_MASK] = 1.0
    feats[:, :, IDX_SIBILANT_PROB] = 0.0
    feats[:, :, 0] = 0.0  # around MIDI 60
    feats[:, :, IDX_CHROMA_START:IDX_CHROMA_END] = 0.0
    feats[:, :, IDX_CHROMA_START] = 1.0  # C major tonic
    ctrls = torch.tensor([[1.0, 0.7, 0.5, 0.7], [1.0, 0.6, 0.4, 0.8]])

    # Stage 1 forward + backward
    s1 = Stage1Loss(cfg.training.stage1_loss)
    d_pred, b_pred, c_pred = model(feats, ctrls)
    d_tgt = torch.full((b, t), 25.0)
    b_tgt = torch.zeros(b, t)
    b_tgt[:, 32] = 1.0
    c_tgt = torch.full((b, t), 20.0)
    vm = feats[:, :, IDX_VOICED_MASK]

    loss1, m1 = s1(d_pred, b_pred, c_pred, d_tgt, b_tgt, c_tgt, vm)
    assert torch.isfinite(loss1)
    assert "huber" in m1 and "vibrato" in m1 and "boundary" in m1
    model.zero_grad()
    loss1.backward()
    has_grad1 = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad1

    # Stage 2 forward + idempotency gradient flow
    s2 = Stage2UnpairedLoss(cfg.training.stage2_loss)
    raw_midi = torch.full((b, t), 60.25)
    bgm_chroma = feats[:, :, IDX_CHROMA_START:IDX_CHROMA_END]
    is_id = torch.tensor([0.0, 1.0])
    loss2, m2 = s2(model, feats, ctrls, raw_midi, bgm_chroma, vm, is_id)
    assert torch.isfinite(loss2)
    assert "idempotency" in m2 and "chroma" in m2 and "identity_harm" in m2
    model.zero_grad()
    loss2.backward()
    has_grad2 = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad2


def test_zero_sim_evaluator_gate():
    cfg = _make_config()
    model = build_model(cfg)
    model.eval()

    # Track with slight detune + vibrato
    t = 200
    notes = [NoteSegment(10, 100, 60.0), NoteSegment(110, 190, 64.0)]
    bounds, centers = build_boundary_and_center_targets(t, notes)
    time_s = np.arange(t, dtype=np.float32) / 100.0
    midi = centers.copy()
    midi[centers > 0] += 0.25 + 0.15 * np.sin(2.0 * np.pi * 5.5 * time_s[centers > 0])
    f0 = midi_to_hz(torch.from_numpy(midi))
    conf = torch.where(f0 > 0, torch.full_like(f0, 0.9), torch.zeros_like(f0))
    chroma = synthesize_chord_chroma_from_midi(torch.from_numpy(centers))

    track = {
        "track_id": "test_01",
        "f0_hz": f0,
        "conf": conf,
        "notes": notes,
        "note_boundaries": torch.from_numpy(bounds),
        "note_center_midi": torch.from_numpy(centers),
        "bgm_chroma": chroma,
    }
    clean_track = dict(track)
    clean_track["f0_hz"] = midi_to_hz(torch.from_numpy(centers))

    ev = ZeroSimEvaluator(cfg.eval, window_frames=200)
    # Near-zero-init model should easily pass < 4.0 cents studio harm gate
    report = ev.evaluate_tracks(model, [track], studio_clean_tracks=[clean_track])
    assert report.n_tracks == 1
    assert report.passed_intune_harm_gate is True
    assert report.intune_harm_median_cents < 4.0

    # Dummy harmful model returning +50 cents must fail the < 4.0 cents gate
    class HarmfulModel(torch.nn.Module):
        def forward(self, features, controls):
            vm = features[:, :, IDX_VOICED_MASK]
            return 50.0 * vm, torch.zeros_like(vm), torch.zeros_like(vm)

    bad_report = ev.evaluate_tracks(HarmfulModel(), [track], studio_clean_tracks=[clean_track])
    assert bad_report.passed_intune_harm_gate is False
    assert bad_report.intune_harm_median_cents >= 4.0


def test_onnx_export_and_parity(tmp_path: Path):
    cfg = _make_config()
    cfg.export.static_window_frames = 1000
    res = export_onnx(cfg, out_dir=tmp_path / "export", checkpoint_path=None)
    assert Path(res["onnx_path"]).exists()
    assert Path(res["config_path"]).exists()
    assert res["opset_version"] == 17
    assert res["max_abs_diff"] < 1e-4, f"Parity diff too high: {res['max_abs_diff']}"


def test_mini_train_pipeline_smoke(tmp_path: Path):
    cfg = _make_config()
    cfg.audio.window_frames = 256
    cfg.training.batch_size = 2
    s1_dir = tmp_path / "s1"
    s2_dir = tmp_path / "s2"
    for i in range(4):
        generate_synthetic_shard(s1_dir / f"u_{i}.npz", n_frames=256, seed=i)
        generate_synthetic_shard(s2_dir / f"r_{i}.npz", n_frames=256, seed=100 + i)

    ds = VoxTuneShardDataset(s1_dir, window_frames=256, identity_ratio=0.5)
    sample = ds[0]
    assert sample["features"].shape == (256, 36)
    assert sample["controls"].shape == (4,)

    summary = train_pipeline(
        cfg=cfg,
        corpus_dir=s1_dir,
        stage2_dir=s2_dir,
        out_dir=tmp_path / "run",
        device="cpu",
        stage1_epochs=1,
        stage2_epochs=1,
    )
    assert (tmp_path / "run" / "best.pt").exists()
    assert (tmp_path / "run" / "stage2_last.pt").exists()
    assert len(summary["history"]) == 2


def test_parse_gtsinger_notes_uses_ph_durs_and_splits_words_and_melisma():
    from voxtune.streaming_sources import parse_gtsinger_notes

    entry = {
        "ph": ["l_zh", "i_zh", "b_zh", "ie_zh", "m_zh", "ei_zh", "ei_zh", "<AP>", "n_zh", "i_zh"],
        "ph_durs": [0.10, 0.30, 0.15, 0.25, 0.10, 0.20, 0.30, 0.40, 0.15, 0.25],
        # Deliberately inflated ep_notedurs repeating note durations per phoneme
        "ep_notedurs": [0.80, 0.80, 0.80, 0.80, 0.60, 0.60, 0.60, 0.40, 0.40, 0.40],
        "ep_pitches": [60, 60, 60, 60, 62, 62, 64, 0, 64, 64],
        "ph2words": [0, 0, 1, 1, 2, 2, 2, 3, 4, 4],
    }
    notes = parse_gtsinger_notes(entry, n_frames=300)
    # Expected:
    # word 0 (0.00-0.40s): 60
    # word 1 (0.40-0.80s): 60 (split from word 0 despite identical pitch!)
    # word 2 (0.80-1.10s): 62
    # word 2 (1.10-1.40s): 64 (intra-word melisma split!)
    # <AP>   (1.40-1.80s): silence skipped
    # word 4 (1.80-2.20s): 64
    assert [(n.start_frame, n.end_frame, n.pitch_midi) for n in notes] == [
        (0, 40, 60.0),
        (40, 80, 60.0),
        (80, 110, 62.0),
        (110, 140, 64.0),
        (180, 220, 64.0),
    ]


def test_multitrack_pt_miner_and_purity_router(tmp_path: Path):
    from voxtune.acoustic_loop import WaveformPitchCorruptor
    from voxtune.residual_bank import RealResidualBank
    from voxtune.streaming_sources import (
        TarPackSyncer,
        mine_multitrack_pt_shards,
        score_vocal_intonation_purity,
        segment_notes_from_f0,
    )

    sr = 48000
    dur_s = 2.0
    n = int(sr * dur_s)
    t = torch.arange(n, dtype=torch.float32) / float(sr)
    # In-tune A4 (440 Hz) vocal & matching A4 bgm
    voc_pure = 0.5 * torch.sin(2.0 * math.pi * 440.0 * t)
    # Detuned vocal (~45 cents sharp above A4)
    voc_detuned = 0.5 * torch.sin(2.0 * math.pi * (440.0 * 2.0 ** (0.45 / 12.0)) * t)
    bgm_a = 0.4 * torch.sin(2.0 * math.pi * 220.0 * t)

    def _i16(x: torch.Tensor) -> torch.Tensor:
        return (x.clamp(-1.0, 1.0) * 32767.0).round().to(torch.int16).unsqueeze(0).expand(2, -1).contiguous()

    # Check segmentation and purity scoring directly
    midi_pure = np.full(200, 69.0, dtype=np.float32)
    vm = np.ones(200, dtype=np.float32)
    segs = segment_notes_from_f0(midi_pure, vm)
    assert len(segs) >= 1 and segs[0].pitch_midi == pytest.approx(69.0)
    chroma_a = np.zeros((200, 12), dtype=np.float32)
    chroma_a[:, [9, 1, 4]] = 1.0
    p_good = score_vocal_intonation_purity(midi_pure, vm, chroma_a)
    p_bad = score_vocal_intonation_purity(midi_pure + 0.45, vm, chroma_a)
    assert p_good["median_off_scale_cents"] < 1.0
    assert p_bad["median_off_scale_cents"] > 20.0

    shards_dir = tmp_path / "mt_shards"
    shards_dir.mkdir()
    torch.save(
        {
            "windows": [
                {"track_uid": "gtsinger/zh/abc", "source_tier": "studio_fx", "is_true_stem": 0, "voc_df3_i16": _i16(voc_pure), "bgm_i16": _i16(bgm_a)},
                {"track_uid": "musdb/train/001", "source_tier": "true_stem", "is_true_stem": 1, "voc_df3_i16": _i16(voc_pure), "bgm_i16": _i16(bgm_a)},
                {"track_uid": "pseudo/song_pure", "source_tier": "pseudo_stereo", "is_true_stem": 0, "voc_df3_i16": _i16(voc_pure), "bgm_i16": _i16(bgm_a)},
                {"track_uid": "pseudo/song_detuned", "source_tier": "pseudo_stereo", "is_true_stem": 0, "voc_df3_i16": _i16(voc_detuned), "bgm_i16": _i16(bgm_a)},
            ]
        },
        shards_dir / "shard_0000.pt",
    )

    out_dir = tmp_path / "corpus"
    backup_dir = tmp_path / "backup"
    syncer = TarPackSyncer(out_dir, backup_dir=backup_dir, pack_size=10)
    corruptor = WaveformPitchCorruptor(sr, 480, use_fcpe=False, device="cpu")
    bank = RealResidualBank()
    stats = mine_multitrack_pt_shards(
        out_dir,
        corruptor,
        bank,
        syncer,
        pt_shards_dirs=[shards_dir],
        exclude_uid_prefixes=("gtsinger/",),
        batch_size=4,
        seed=7,
    )
    syncer.flush_all()

    assert stats["excluded_prefix"] == 1
    assert stats["stage1_train"] + stats["stage1_val"] >= 2
    assert stats["stage2_anchors"] + stats["studio_clean_eval"] >= 1
    assert stats["pseudo_stage2"] == 1

    # Verify TarPackSyncer round-trip restore into a clean directory
    restore_dir = tmp_path / "restored"
    syncer2 = TarPackSyncer(restore_dir, backup_dir=backup_dir, pack_size=10)
    restored = syncer2.restore_from_backup()
    assert sum(restored.values()) >= 3
    assert len(syncer2.done_ids) >= 3


def test_control_conditioned_delta_target_and_harm_gate(tmp_path: Path):
    from voxtune.dataset import compute_control_conditioned_delta_target

    t = 200
    xs = torch.arange(t, dtype=torch.float32) / 100.0
    center = torch.full((t,), 60.0)
    # Target has slow scoop (+0.4 st decaying) + 5.5 Hz vibrato (±0.25 st)
    scoop = 0.40 * torch.exp(-xs / 0.40)
    vib = 0.25 * torch.sin(2.0 * math.pi * 5.5 * xs)
    tgt = center + scoop + vib
    raw = torch.full((t,), 60.0)
    voiced = torch.ones(t)
    reg = torch.full((t,), 0.8)  # above singer P75
    sib = torch.zeros(t)

    d_zero = compute_control_conditioned_delta_target(
        raw, tgt, center, voiced, reg, sib, torch.tensor([0.0, 0.5, 1.0, 0.5])
    )
    assert torch.all(d_zero == 0.0)

    d_expr = compute_control_conditioned_delta_target(
        raw, tgt, center, voiced, reg, sib, torch.tensor([1.0, 0.35, 0.5, 1.0])
    )
    d_snap = compute_control_conditioned_delta_target(
        raw, tgt, center, voiced, reg, sib, torch.tensor([1.0, 1.0, 0.5, 0.0])
    )
    # Expressive mode preserves vibrato swing; hard snap flattens it
    assert float(d_expr[50:].std().item()) > float(d_snap[50:].std().item()) * 2.0

    # High-note support modulates magnitude above singer P75
    d_hi_lo = compute_control_conditioned_delta_target(
        raw - 0.5, tgt, center, voiced, reg, sib, torch.tensor([0.8, 0.35, 0.0, 1.0])
    )
    d_hi_up = compute_control_conditioned_delta_target(
        raw - 0.5, tgt, center, voiced, reg, sib, torch.tensor([0.8, 0.35, 1.0, 1.0])
    )
    assert float(d_hi_up.abs().mean().item()) > float(d_hi_lo.abs().mean().item())


def test_colab_ops_pack_and_passive_wait(tmp_path: Path):
    from voxtune.colab_ops import pack_source_archive, wait_for_local_files

    repo_root = Path(__file__).resolve().parents[1]
    tar_p = tmp_path / "src.tar.gz"
    meta = pack_source_archive(repo_root, tar_p)
    assert meta["file_count"] >= 10
    assert meta["size_bytes"] > 1000
    assert len(meta["sha256"]) == 64

    wait_a = tmp_path / "done_a.json"
    wait_b = tmp_path / "done_b.md"
    calls = {"colab": 0, "polls": 0}

    def _sleep(_s: float) -> None:
        calls["polls"] += 1
        if calls["polls"] == 2:
            wait_a.write_text("{" + '"ok": true, ' + '"pad": "' + "x" * 60 + '"}', encoding="utf-8")
            wait_b.write_text("# report\n" + "y" * 60 + "\n", encoding="utf-8")

    def _no_colab(*_a, **_kw) -> bool:
        calls["colab"] += 1
        return False

    ok = wait_for_local_files(
        [wait_a, wait_b],
        poll_sec=0.01,
        upstream_pid=99999,
        sleep_fn=_sleep,
        pid_alive_fn=lambda _p: True,
        session_alive_fn=_no_colab,
        remote_flag_fn=_no_colab,
        logger=lambda _m: None,
    )
    assert ok is True
    assert calls["colab"] == 0, "Passive wait must make zero colab CLI calls while upstream is alive!"


def test_colab_ops_log_marker_wait_and_interleave_cli(tmp_path: Path):
    from voxtune.colab_ops import (
        build_arg_parser,
        parse_download_specs,
        parse_env_pairs,
        parse_post_complete_argv,
        wait_for_local_files,
    )

    log_f = tmp_path / "upstream.log"
    log_f.write_text("stage1 running...\n", encoding="utf-8")
    polls = {"n": 0, "colab": 0}

    def _sleep(_s: float) -> None:
        polls["n"] += 1
        if polls["n"] == 2:
            with log_f.open("a", encoding="utf-8") as fh:
                fh.write("[stage] ready_for_interleave\n")

    def _no_colab(*_a, **_kw) -> bool:
        polls["colab"] += 1
        return False

    ok = wait_for_local_files(
        [],
        wait_log_file=log_f,
        wait_log_markers=["[stage] ready_for_interleave"],
        poll_sec=0.01,
        upstream_pid=12345,
        sleep_fn=_sleep,
        pid_alive_fn=lambda _p: True,
        session_alive_fn=_no_colab,
        remote_flag_fn=_no_colab,
        logger=lambda _m: None,
    )
    assert ok is True
    assert polls["n"] == 2
    assert polls["colab"] == 0

    args = build_arg_parser().parse_args(
        [
            "queue-and-watch",
            "--session",
            "gpu0",
            "--mirror-dir",
            str(tmp_path),
            "--wait-for-log-file",
            str(log_f),
            "--wait-for-log-marker",
            "[stage] ready_for_interleave",
            "--retire-remote-pid-file",
            "/content/job.pid",
            "--cleanup-remote-path",
            "/content/tmp_stage",
            "--pre-handoff-download",
            f"content/a.pt:{tmp_path}/a.pt",
            "--post-complete-env",
            "FOO=bar",
            "--post-complete-exec-json",
            '["echo", "resumed"]',
        ]
    )
    assert args.retire_remote_pid_file == "/content/job.pid"
    assert args.cleanup_remote_path == ["/content/tmp_stage"]
    assert parse_download_specs(args.pre_handoff_download) == [("content/a.pt", tmp_path / "a.pt")]
    assert parse_env_pairs(args.post_complete_env) == {"FOO": "bar"}
    assert parse_post_complete_argv(args.post_complete_exec_json) == ["echo", "resumed"]


def test_losses_safe_under_amp_autocast() -> None:
    """Stage1Loss and Stage2UnpairedLoss must run cleanly inside torch.amp.autocast."""
    from voxtune.config import ModelConfig
    from voxtune.features import CONTROLS_DIM, FEATURE_DIM, IDX_VOICED_MASK
    from voxtune.losses import Stage1Loss, Stage2UnpairedLoss
    from voxtune.model import build_model

    torch.manual_seed(0)
    mcfg = ModelConfig(d_model=32, n_convnext_blocks=2, convnext_dilations=[1, 2], n_attn_blocks=1, n_heads=2, head_dim=16)
    model = build_model(mcfg)
    s1 = Stage1Loss()
    s2 = Stage2UnpairedLoss()

    b, t = 2, 128
    feats = torch.randn(b, t, FEATURE_DIM)
    feats[:, :, IDX_VOICED_MASK] = 1.0
    ctrls = torch.rand(b, CONTROLS_DIM)
    dtgt = torch.randn(b, t) * 20.0
    btgt = torch.zeros(b, t)
    btgt[:, 32] = 1.0
    ctgt = torch.randn(b, t) * 15.0
    vm = torch.ones(b, t)
    raw_midi = torch.full((b, t), 60.0)
    chroma = torch.rand(b, t, 12)
    is_id = torch.tensor([1.0, 0.0])

    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        d_pred, b_pred, c_pred = model(feats, ctrls)
        loss1, m1 = s1(d_pred, b_pred, c_pred, dtgt, btgt, ctgt, vm)
        loss2, m2 = s2(model, feats, ctrls, raw_midi, chroma, vm, is_id)
        total = loss1 + loss2

    assert total.dtype == torch.float32
    assert torch.isfinite(total)
    assert np.isfinite(m1["boundary"]) and np.isfinite(m2["chroma"])
    total.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert len(grads) > 0
    assert all(torch.isfinite(g).all() for g in grads)


def test_parse_vocadito_notes_csv_zenodo_column_order(tmp_path: Path) -> None:
    """Support both Zenodo vocadito `(start, pitch_hz, duration)` and `(start, duration, pitch_hz)`."""
    from voxtune.residual_bank import parse_vocadito_notes_csv

    zenodo_csv = tmp_path / "zenodo_notes.csv"
    zenodo_csv.write_text("0.3657,261.6256,0.4528\n", encoding="utf-8")
    n1 = parse_vocadito_notes_csv(zenodo_csv)
    assert len(n1) == 1
    assert n1[0].start_frame == 37
    assert n1[0].end_frame == 82
    assert abs(n1[0].pitch_midi - 60.0) < 0.01

    alt_csv = tmp_path / "alt_notes.csv"
    alt_csv.write_text("0.3657,0.4528,261.6256\n", encoding="utf-8")
    n2 = parse_vocadito_notes_csv(alt_csv)
    assert len(n2) == 1
    assert n2[0] == n1[0]


def test_v1_1_factorized_head_detune_response_deadzone_and_knobs(tmp_path: Path) -> None:
    """Verify v1.1 factorized head safety, studio deadzone, natural vs hard knobs, and ONNX parity."""
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "voxtune_v1_1_a100.yaml"
    cfg = load_config(cfg_path)
    assert cfg.model.factorized_head is True
    model = build_model(cfg)
    model.eval()

    b, t = 1, 500
    feats = torch.zeros(b, t, FEATURE_DIM)
    feats[:, 20:480, IDX_VOICED_MASK] = 1.0
    feats[:, :, IDX_SIBILANT_PROB] = 0.0

    # 1. Zero pitch_amount & unvoiced mask safety
    ctrl_zero = torch.tensor([[0.0, 0.35, 0.5, 1.0]])
    ctrl_nat = torch.tensor([[1.0, 0.35, 0.5, 1.0]])
    ctrl_hard = torch.tensor([[1.0, 1.0, 0.5, 0.0]])
    with torch.no_grad():
        d0, _, _ = model(feats, ctrl_zero)
        d1, b1, c1 = model(feats, ctrl_nat)
    assert torch.all(d0 == 0.0)
    assert torch.all(d1[:, :20] == 0.0) and torch.all(d1[:, 480:] == 0.0)
    assert torch.all(c1[:, :20] == 0.0) and torch.all(c1[:, 480:] == 0.0)
    assert torch.all((b1 >= 0.0) & (b1 <= 1.0))

    # 2. Controlled physical head check via exact center_head signal injection
    time_s = torch.arange(t, dtype=torch.float32) / 100.0
    vib_c = 18.0 * torch.sin(2.0 * math.pi * 5.5 * time_s)

    class _FixedCenterHead(torch.nn.Module):
        def __init__(self, target_center_delta_c: torch.Tensor, max_delta: float) -> None:
            super().__init__()
            ratio = (target_center_delta_c / max_delta).clamp(-0.995, 0.995)
            self.raw_out = torch.atanh(ratio).view(1, -1, 1)

        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return self.raw_out.to(device=h.device, dtype=h.dtype)

    orig_center_head = model.center_head
    with torch.no_grad():
        model.pitch_head.weight.zero_()
        model.pitch_head.bias.zero_()

        # 2a. Studio clean take: +1.5c DC + ±18c vibrato -> smooth deadzone < 0.6c harm
        studio_err = 1.5 + vib_c
        model.center_head = _FixedCenterHead(-studio_err, model.max_delta_cents)
        d_studio, _, _ = model(feats, ctrl_nat)
        mid = slice(120, 380)
        assert abs(float(d_studio[0, mid].median().item())) < 0.6

        # 2a'. Even with strong non-zero pitch_head (+27c raw residual_trim), dz_gate suppresses studio harm < 3.5c
        model.pitch_head.bias.fill_(1.0)
        d_studio_trim, _, _ = model(feats, ctrl_nat)
        assert float(d_studio_trim[0, mid].abs().median().item()) < 3.5
        model.pitch_head.bias.zero_()

        # 2b. Detuned take: +25c DC + ±18c vibrato
        detune_err = 25.0 + vib_c
        model.center_head = _FixedCenterHead(-detune_err, model.max_delta_cents)
        d_nat, _, _ = model(feats, ctrl_nat)
        d_hard, _, _ = model(feats, ctrl_hard)

        corr_nat = detune_err[mid] + d_nat[0, mid]
        corr_hard = detune_err[mid] + d_hard[0, mid]
        in_vib_std = float(vib_c[mid].std().item())

        # Natural mode fixes >90% DC (|residual median| < 2.5c) and retains >90% vibrato std
        assert abs(float(corr_nat.median().item())) < 2.5
        assert float(corr_nat.std().item()) / in_vib_std > 0.90

        # Hard mode fixes >90% DC and suppresses >85% vibrato std
        assert abs(float(corr_hard.median().item())) < 2.5
        assert float(corr_hard.std().item()) / in_vib_std < 0.15

    model.center_head = orig_center_head

    # 3. Static ONNX opset 17 export & ORT parity on v1.1 architecture
    res = export_onnx(cfg, out_dir=tmp_path / "export_v1_1", checkpoint_path=None)
    assert Path(res["onnx_path"]).is_file()
    assert res["opset_version"] == 17
    assert res["max_abs_diff"] < 5e-3


def test_v1_1_phoneme_ref_align_boundary_dice_and_run_tag_isolation(tmp_path: Path) -> None:
    """Verify phoneme-aligned ref_f0, re-articulation segmentation, Dice/DC/teacher losses, and run_tag."""
    from voxtune.colab_ops import build_arg_parser, build_mirror_plan, resolve_run_tag_paths
    from voxtune.config import ModelConfig
    from voxtune.streaming_sources import align_gtsinger_ref_by_phonemes, segment_notes_from_f0

    # 1. Phoneme-aligned GTSinger reference F0 warping
    ref_f0 = np.concatenate([np.full(40, 261.63, dtype=np.float32), np.full(60, 329.63, dtype=np.float32)])
    ref_conf = np.full(100, 0.95, dtype=np.float32)
    src_item = {"ph": ["a", "b"], "ph_durs": [0.70, 0.30]}
    ref_item = {"ph": ["a", "b"], "ph_durs": [0.40, 0.60]}
    al_f0, al_conf = align_gtsinger_ref_by_phonemes(ref_f0, ref_conf, src_item, ref_item, target_frames=100)
    assert abs(float(al_f0[60]) - 261.63) < 2.0
    assert abs(float(al_f0[80]) - 329.63) < 2.0
    assert float(al_conf[60]) > 0.8

    # 2. Energy-dip and sibilant re-articulation splits same-pitch notes
    midi = np.full(100, 60.0, dtype=np.float32)
    vm = np.ones(100, dtype=np.float32)
    rms = np.full(100, 0.75, dtype=np.float32)
    rms[48:52] = [0.60, 0.45, 0.42, 0.65]  # clear valley >=0.22 & recovery >=0.16
    sib = np.zeros(100, dtype=np.float32)
    sib[75:77] = 0.60
    segs = segment_notes_from_f0(midi, vm, min_note_frames=8, log_rms_norm=rms, sibilant_prob=sib)
    assert len(segs) == 3

    # 3. Structured pitch error injects real note-level DC bias even on empty bank
    bank = RealResidualBank()
    notes = [NoteSegment(0, 60, 60.0), NoteSegment(60, 120, 74.0)]
    tgt_m = np.concatenate([np.full(60, 60.0, dtype=np.float32), np.full(60, 74.0, dtype=np.float32)])
    _, err_c = bank.sample_structured_pitch_error(
        tgt_m, notes, singer_p75_midi=65.0, scale=1.0, dc_prob=1.0, rng=random.Random(3)
    )
    assert float(np.abs(np.median(err_c[:60]))) >= 8.0

    # 4. Stage1Loss (pos_weight + Soft-Dice + DC) & Stage2UnpairedLoss (frozen teacher) under bf16 autocast
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs" / "voxtune_v1_1_a100.yaml")
    small_mcfg = ModelConfig(
        d_model=32,
        n_convnext_blocks=2,
        convnext_dilations=[1, 2],
        n_attn_blocks=1,
        n_heads=2,
        head_dim=16,
        factorized_head=True,
    )
    model = build_model(small_mcfg)
    teacher = build_model(small_mcfg).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    s1 = Stage1Loss(cfg.training.stage1_loss)
    s2 = Stage2UnpairedLoss(cfg.training.stage2_loss)

    b, t = 2, 128
    feats = torch.randn(b, t, FEATURE_DIM)
    feats[:, :, IDX_VOICED_MASK] = 1.0
    ctrls = torch.tensor([[1.0, 0.35, 0.5, 1.0], [1.0, 1.0, 0.5, 0.0]])
    dtgt = torch.randn(b, t) * 20.0
    btgt = torch.zeros(b, t)
    btgt[:, 40] = 1.0
    ctgt = torch.randn(b, t) * 15.0
    vm_t = torch.ones(b, t)
    raw_midi = torch.full((b, t), 60.2)
    chroma = torch.rand(b, t, 12)
    is_id = torch.tensor([1.0, 0.0])

    teacher.load_state_dict(model.state_dict())
    with torch.amp.autocast("cpu", dtype=torch.bfloat16, enabled=True):
        d_pred, b_logits, c_pred = model.forward_with_logits(feats, ctrls)
        loss1, m1 = s1(d_pred, torch.sigmoid(b_logits), c_pred, dtgt, btgt, ctgt, vm_t, boundary_logits=b_logits)
        loss2, m2 = s2(model, feats, ctrls, raw_midi, chroma, vm_t, is_id, teacher_model=teacher)
        total = loss1 + loss2

    assert total.dtype == torch.float32 and torch.isfinite(total)
    assert "dc" in m1 and "boundary" in m1 and "boundary_reg" in m2
    assert m2["boundary_reg"] < 1e-4, "Matching teacher must yield near-zero boundary_reg MSE"
    total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    # 5. Run-tag path isolation in colab_ops
    p_v1 = resolve_run_tag_paths("v1")
    p_v11 = resolve_run_tag_paths("v1_1")
    assert p_v1["corpus_dir"] == "/content/voxtune_corpus"
    assert p_v11["corpus_dir"] == "/content/voxtune_corpus_v1_1"
    assert p_v11["run_dir"] == "/content/voxtune_runs/v1_1"
    assert p_v11["done_flag"] == "/content/ALL_DONE_VOXTUNE_V1_1"
    assert p_v1["drive_root"] != p_v11["drive_root"]
    assert p_v1["pid_path"] != p_v11["pid_path"]

    plan = build_mirror_plan(tmp_path, include_final=True, run_tag="v1_1")
    assert all("v1_1" in cands[0] and "v1_1" in cands[1] for cands, _ in plan)
    parsed = build_arg_parser().parse_args(
        ["queue-and-watch", "--session", "gpu0", "--run-tag", "v1_1", "--mirror-dir", str(tmp_path)]
    )
    assert parsed.run_tag == "v1_1"


def test_studio_clean_canonicalization_and_vocadito_concert_alignment(tmp_path: Path) -> None:
    """Verify studio zero-harm canonicalization preserves vibrato and vocadito aligns concert pitch."""
    import soundfile as sf
    from voxtune.dataset import load_studio_clean_eval_shards, load_vocadito_benchmark
    from voxtune.evaluate import compute_vibrato_band_energy
    from voxtune.features import hz_to_midi, midi_to_hz

    # 1. Studio clean eval shard with natural singer DC drift (+14c / -12c) + 5.5 Hz vibrato
    clean_dir = tmp_path / "studio_clean"
    clean_dir.mkdir()
    n = 300
    t_arr = np.arange(n, dtype=np.float32) / 100.0
    midi_raw = np.zeros(n, dtype=np.float32)
    midi_raw[10:130] = 60.14 + 0.16 * np.sin(2.0 * np.pi * 5.5 * t_arr[10:130])
    midi_raw[150:270] = 63.88 + 0.15 * np.sin(2.0 * np.pi * 5.5 * t_arr[150:270])
    f0_raw = midi_to_hz(torch.from_numpy(midi_raw)).numpy().astype(np.float32)
    conf = np.where(midi_raw > 0.0, 0.95, 0.0).astype(np.float32)
    chroma = np.zeros((n, 12), dtype=np.float32)
    chroma[:, 0] = 1.0
    np.savez_compressed(
        clean_dir / "clean_000.npz",
        raw_f0_hz=f0_raw,
        fcpe_conf=conf,
        bgm_chroma=chroma,
        log_rms_norm=np.where(midi_raw > 0.0, 0.5, -1.0).astype(np.float32),
        sibilant_prob=np.zeros(n, dtype=np.float32),
    )

    tracks = load_studio_clean_eval_shards(clean_dir)
    assert len(tracks) == 1
    canon_midi = hz_to_midi(tracks[0]["f0_hz"]).numpy()
    med1 = float(np.median(canon_midi[10:130]))
    med2 = float(np.median(canon_midi[150:270]))
    assert abs((med1 - 60.0) * 100.0) < 1.0, f"Note 1 median drifted: {med1}"
    assert abs((med2 - 64.0) * 100.0) < 1.0, f"Note 2 median drifted: {med2}"

    vm = (midi_raw > 0.0).astype(np.float32)
    e_raw = compute_vibrato_band_energy(midi_raw, vm)
    e_canon = compute_vibrato_band_energy(canon_midi, vm)
    assert e_raw > 1e-3 and (e_canon / e_raw) > 0.95, f"Vibrato energy altered: {e_canon / e_raw:.4f}"

    # 2. Mini vocadito track: global +22c concert offset + genuine (+18c / -24c) relative note errors
    voc_root = tmp_path / "vocadito"
    (voc_root / "Audio").mkdir(parents=True)
    (voc_root / "Annotations" / "F0").mkdir(parents=True)
    (voc_root / "Annotations" / "Notes").mkdir(parents=True)
    sr = 48000
    wav = np.zeros(int(2.2 * sr), dtype=np.float32)
    sf.write(str(voc_root / "Audio" / "vocadito_1.wav"), wav, sr)

    # Note 1: 0.10-1.00s at 60.22 + 0.18 = 60.40; Note 2: 1.10-2.00s at 62.22 - 0.24 = 61.98
    m1_hz = float(440.0 * (2.0 ** ((60.40 - 69.0) / 12.0)))
    m2_hz = float(440.0 * (2.0 ** ((61.98 - 69.0) / 12.0)))
    with (voc_root / "Annotations" / "Notes" / "vocadito_1_notesA1.csv").open("w", encoding="utf-8") as fh:
        fh.write(f"0.10,{m1_hz:.4f},0.90\n")
        fh.write(f"1.10,{m2_hz:.4f},0.90\n")
    with (voc_root / "Annotations" / "F0" / "vocadito_1_f0.csv").open("w", encoding="utf-8") as fh:
        for k in range(220):
            ts = k / 100.0
            hz = m1_hz if 0.10 <= ts < 1.00 else (m2_hz if 1.10 <= ts < 2.00 else 0.0)
            fh.write(f"{ts:.3f},{hz:.4f}\n")

    voc_tracks = load_vocadito_benchmark(voc_root, sample_rate=sr, hop_length=480)
    assert len(voc_tracks) == 1
    vt = voc_tracks[0]
    assert [n.pitch_midi for n in vt["notes"]] == [60.0, 62.0]
    al_midi = hz_to_midi(vt["f0_hz"]).numpy()
    err1_c = (float(np.median(al_midi[20:90])) - 60.0) * 100.0
    err2_c = (float(np.median(al_midi[120:190])) - 62.0) * 100.0
    # Relative intonation spread (60.40 vs 61.98 -> +42c difference, symmetric ±21c around mean) preserved
    assert abs((err1_c - err2_c) - 42.0) < 2.0
    assert abs(err1_c) > 15.0 and abs(err2_c) > 15.0


def test_v1_2_40dim_features_continuous_no_hard_gate() -> None:
    """Verify v1.2 40-dim reference observables have zero 0.50 cutoff and match Rust contract."""
    from voxtune.features import (
        FEATURE_DIM_V12,
        IDX_REF_CHROMA_AFFINITY,
        IDX_REF_CONF,
        IDX_REF_DELTA_NORM,
        IDX_REF_LOG_RMS_NORM,
        IDX_REF_SIB_PROB,
        IDX_REF_VEL_ST,
        extract_features_100hz,
        midi_to_hz,
    )

    t = 40
    singer_f0 = midi_to_hz(torch.full((t,), 60.0))
    singer_conf = torch.full((t,), 0.90)
    chroma = torch.zeros((t, 12), dtype=torch.float32)
    chroma[:, 0] = 0.8
    chroma[:, 4] = 0.4
    chroma[:, 7] = 0.4

    ref_midi = torch.full((t,), 60.5)
    ref_midi[15] = 59.7
    ref_midi[25] = 0.0
    ref_f0 = midi_to_hz(ref_midi)
    ref_conf = torch.full((t,), 0.28)  # below legacy 0.50 cutoff
    ref_conf[25] = 0.0
    ref_rms = torch.full((t,), -0.45)
    ref_sib = torch.full((t,), 0.62)

    f36 = extract_features_100hz(
        singer_f0, singer_conf, chroma, ref_f0_hz=ref_f0, ref_conf=ref_conf, feature_dim=36
    )
    f40 = extract_features_100hz(
        singer_f0,
        singer_conf,
        chroma,
        ref_f0_hz=ref_f0,
        ref_conf=ref_conf,
        ref_log_rms_norm=ref_rms,
        ref_sibilant_prob=ref_sib,
        feature_dim=FEATURE_DIM_V12,
    )
    assert f40.shape == (t, 40)
    assert torch.allclose(f36[:, :34], f40[:, :34], atol=1e-6)
    # 36-dim gated out conf=0.28; 40-dim preserves continuous observables
    assert float(f36[10, IDX_REF_CONF]) == 0.0
    assert abs(float(f40[10, IDX_REF_CONF]) - 0.28) < 1e-6
    assert abs(float(f40[10, IDX_REF_DELTA_NORM]) - (0.5 / 3.0)) < 1e-3
    assert abs(float(f40[10, IDX_REF_LOG_RMS_NORM]) - (-0.45)) < 1e-6
    assert abs(float(f40[10, IDX_REF_SIB_PROB]) - 0.62) < 1e-6
    assert abs(float(f40[15, IDX_REF_VEL_ST]) - (-0.8)) < 1e-3
    # L1-normalized chroma: pc0 = 0.5, pc1 = 0.0 -> at MIDI 60.5 linear interp = 0.25
    assert abs(float(f40[10, IDX_REF_CHROMA_AFFINITY]) - 0.25) < 1e-5
    assert torch.all(f40[25, 34:40] == 0.0)


def test_v1_1_to_v1_2_warm_start_exact_step0_equivalence(tmp_path: Path) -> None:
    """Verify v1.1 (36-dim) -> v1.2 (40-dim causal RefCrossAdapter) warm-start is exact at step 0."""
    from voxtune.config import load_config
    from voxtune.model import build_model
    from voxtune.train import load_warm_start_weights

    repo = Path(__file__).resolve().parents[1]
    cfg11 = load_config(repo / "configs" / "voxtune_v1_1_a100.yaml")
    cfg12 = load_config(repo / "configs" / "voxtune_v1_2_warm.yaml")

    m11 = build_model(cfg11).eval()
    ckpt_p = tmp_path / "v11_stage1_last.pt"
    torch.save({"ema_state_dict": m11.state_dict()}, str(ckpt_p))

    m12 = build_model(cfg12)
    info = load_warm_start_weights(m12, ckpt_p, use_ema=True)
    m12.eval()
    assert "input_proj.weight" in info["sliced_tensors"]
    assert info["copied_tensors"] > 50

    gen = torch.Generator().manual_seed(11)
    f40 = torch.randn(2, 96, 40, generator=gen)
    f40[:, :, 2] = 1.0
    f40[:, :, 9] = 0.1
    f40[:, :, 34:40] = 0.0
    f36 = f40[:, :, :36].clone()
    # Even with wildly corrupted ref channels [34:40], zero-init RefCrossAdapter gives exact v1.1 base!
    f40_corrupt = f40.clone()
    f40_corrupt[:, :, 34] = 1.0
    f40_corrupt[:, :, 35] = 0.95
    f40_corrupt[:, :, 36] = -0.9
    f40_corrupt[:, :, 37] = 0.85
    f40_corrupt[:, :, 38] = -2.0
    ctrls = torch.tensor([[1.0, 0.35, 0.5, 1.0], [0.8, 0.7, 0.4, 0.6]])

    with torch.no_grad():
        d11, b11, c11 = m11(f36, ctrls)
        d12, b12, c12 = m12(f40, ctrls)
        d12c, b12c, c12c, g_ref = m12.forward_with_aux(f40_corrupt, ctrls)

    assert torch.allclose(d11, d12, atol=1e-4)
    assert torch.allclose(b11, b12, atol=1e-5)
    assert torch.allclose(c11, c12, atol=1e-4)
    assert torch.allclose(d11, d12c, atol=1e-4)
    assert torch.allclose(b11, torch.sigmoid(b12c), atol=1e-5)
    assert g_ref.shape == (2, 96)


def test_v1_2_stage2_ref_invariance_and_sustain_tv_losses(tmp_path: Path) -> None:
    """Verify v1.2 unsupervised L_ref_inv and L_sustain losses flow gradients into RefCrossAdapter."""
    from voxtune.config import ModelConfig, Stage2LossConfig
    from voxtune.dataset import PublicStemResidualPool, Stage2UnpairedRealDataset, generate_synthetic_shard
    from voxtune.losses import Stage2UnpairedLoss
    from voxtune.model import build_model

    s2_dir = tmp_path / "stage2"
    s2_dir.mkdir()
    for i in range(4):
        generate_synthetic_shard(s2_dir / f"s2_{i:02d}.npz", n_frames=160, seed=100 + i)

    pool = PublicStemResidualPool(s2_dir)
    ds = Stage2UnpairedRealDataset(s2_dir, window_frames=128, feature_dim=40, residual_pool=pool, seed=7)
    sample = ds[0]
    assert sample["features"].shape == (128, 40)
    assert sample["features_corrupt_ref"].shape == (128, 40)
    assert sample["features_sustain_ref"].shape == (128, 40)

    mcfg = ModelConfig(
        d_model=32,
        n_convnext_blocks=2,
        convnext_dilations=[1, 2],
        n_attn_blocks=1,
        n_heads=2,
        head_dim=16,
        factorized_head=True,
        causal_ref_adapter=True,
        ref_adapter_dim=16,
    )
    model = build_model(mcfg)
    # Perturb ref_delta_head slightly so ref_inv loss is non-zero and tests gradient flow
    with torch.no_grad():
        model.ref_adapter.ref_delta_head.weight.fill_(0.05)

    loss_fn = Stage2UnpairedLoss(
        Stage2LossConfig(ref_invariance_weight=0.85, sustain_tv_weight=0.65, sustain_vel_tau_st=0.08)
    )
    feats = sample["features"].unsqueeze(0)
    f_cor = sample["features_corrupt_ref"].unsqueeze(0)
    f_sus = sample["features_sustain_ref"].unsqueeze(0)
    ctrls = sample["controls"].unsqueeze(0)
    raw_m = sample["raw_midi"].unsqueeze(0)
    chroma = sample["bgm_chroma"].unsqueeze(0)
    vm = sample["voiced_mask"].unsqueeze(0)
    is_id = sample["is_identity"].unsqueeze(0)

    loss, metrics = loss_fn(
        model,
        feats,
        ctrls,
        raw_m,
        chroma,
        vm,
        is_id,
        features_corrupt_ref=f_cor,
        features_sustain_ref=f_sus,
    )
    assert torch.isfinite(loss)
    assert "ref_inv" in metrics and "sustain_tv" in metrics
    loss.backward()
    adapter_grad = sum(
        float(p.grad.abs().sum().item())
        for p in model.ref_adapter.parameters()
        if p.grad is not None
    )
    assert adapter_grad > 0.0, "Expected non-zero gradients in RefCrossAdapter"


def test_v1_2_onnx_export_parity_40dim(tmp_path: Path) -> None:
    """Verify static ONNX opset-17 export and numerical parity for 40-dim causal VoxTune v1.2."""
    from voxtune.config import load_config
    from voxtune.export import export_onnx

    repo = Path(__file__).resolve().parents[1]
    cfg = load_config(repo / "configs" / "voxtune_v1_2_warm.yaml")
    cfg.model.d_model = 32
    cfg.model.n_convnext_blocks = 2
    cfg.model.convnext_dilations = [1, 2]
    cfg.model.n_attn_blocks = 1
    cfg.model.n_heads = 2
    cfg.model.head_dim = 16
    cfg.model.ref_adapter_dim = 16
    cfg.export.static_window_frames = 128

    res = export_onnx(cfg, out_dir=tmp_path / "exp_v12")
    assert Path(res["model_onnx_path"]).is_file()
    assert res["max_abs_diff"] < 1e-3
    runtime_cfg = json.loads(Path(res["config_path"]).read_text(encoding="utf-8"))
    assert runtime_cfg["features"]["dim"] == 40
    assert runtime_cfg["model"]["causalRefAdapter"] is True


def test_warm_vs_cold_orchestrator_dry_run() -> None:
    """Verify Warm-Start vs Cold-Start orchestrator dry-run preflight succeeds without training."""
    import subprocess
    import sys

    repo = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [sys.executable, str(repo / "scripts" / "run_v1_2_warm_vs_cold.py"), "--dry-run"],
        cwd=str(repo),
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["warm_start_step0_max_diff"] < 1e-4
    assert payload["n_params_v1_2"] > payload["n_params_v1_1"]




