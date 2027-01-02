# VoxTune

**VoxTune** is an accompaniment- and reference-aware neural pitch correction and note segmentation framework operating on 100 Hz vocal feature streams. Rather than resynthesizing black-box audio waveforms directly inside the neural network, VoxTune predicts bounded, expressive pitch-correction and segmentation trajectories consumed by deterministic host-application DSP resynthesizers.

[Source License (`Apache-2.0`)](LICENSE) · [Pretrained Weights Policy (`CC BY-NC-SA 4.0`)](WEIGHTS_LICENSE.md)

---

## Overview and Design Principles

- **Parametric Pitch Trajectory Control** — Predicts frame-level pitch-correction offsets (`delta_cents`), note onset probabilities (`note_boundary_probs`), and target note-center offsets (`note_center_delta_cents`) at 100 Hz (10 ms frame stride), preserving vocal timbre, lyrics, and micro-expression outside the neural path.
- **12-Key Transposition and Concert-Pitch Equivariance** — Internal canonicalization transforms vocal pitch, dual-band accompaniment chroma, and reference contours into a key- and tuning-invariant representation (`A4 != 440 Hz` continuous concert-pitch calibration), ensuring consistent intonation behavior across all musical keys.
- **Strict Safety Invariants** — Guarantees identically zero pitch displacement when `pitch_amount == 0` or on unvoiced frames, applies smooth deadzone gating around already in-tune studio vocals (`< 4.0 cents` median harm gate), and attenuates correction across sibilant/unvoiced regions.
- **Static-Graph On-Device Export** — Constructed exclusively from static tensor operations (`Mod`-free floor arithmetic and fixed-window attention/pooling) for deterministic deployment to **ONNX Runtime (`opset 17`)** and **Apple 27 `CoreAI` FP16 (`.aimodel`)**.

## Model Architecture

### VoxTune v2 (`VoxTuneNetV2`, 64-Dim, 40.0 s Context)

`VoxTuneNetV2` (`configs/voxtune_v2.yaml`, ~7.3M parameters) employs a three-layer orthogonally decoupled Hourglass Conformer-RoPE topology (`100 Hz -> 50 Hz -> 100 Hz`, 4,000-frame window with 800-frame overlap):

1. **Layer 1: Isolated Solo Singer Trunk** — Reads only the 54-dimensional vocal, FCPE posterior uncertainty, and dual-band accompaniment representation (`[0..53]`) conditioned via Feature-wise Linear Modulation (`FiLM`) on the 4-dimensional user control vector. Note-boundary detection and expressive glide gating depend strictly on this solo trunk, preventing reference-track bleed or phrase-end dropouts from perturbing note segmentation.
2. **Layer 2: Rubato Reference Alignment and Evidence-Gated 12-Pitch-Class Lattice** — A 50 Hz banded cross-attention module (`RefRubatoCrossAttention`, `±800 ms` rubato window) with pairwise circular pitch-interval matching and a learnable zero-value Null/Sink Token (`p_sink`) aligns asynchronous unison guide vocals while routing harmony intervals, early releases, glottal sighs, and stem-separation residuals to the sink. Time-aligned reference evidence (`1 - p_sink`) and harmonicity-gated bass/chord chroma feed a transposition-equivariant 12-pitch-class scorer pooled across boundary-gated bilateral segments.
3. **Layer 3: Expressive Factorized Contour Composer** — Decomposes target note-center error into sustained DC offset, transient onset/legato glide, and `4.0–8.5 Hz` vibrato modulation, applying user-controlled `pitch_amount`, `pitch_speed`, `high_note_support`, and `vibrato_preserve` scaling.

### Legacy v1.x Compatibility (`VoxTuneNet`, 36-Dim / 40-Dim, 10.0 s Context)

For lightweight deployments, `VoxTuneNet` (`configs/voxtune_v1_1_a100.yaml`, `configs/voxtune_v1_2_cold.yaml`, ~2.55M parameters) remains supported, combining six dilated `ConvNeXt-1D` blocks, two `RoPE` multi-head self-attention blocks, and the factorized physical pitch head over 1,000-frame (`10.0 s`) windows.

## Runtime I/O Contract

| Tensor | Role | Shape (`v2` / `v1.x`) | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `features` | Input | `[B, 4000, 64]` / `[B, 1000, 36\|40]` | `float32` (100 Hz) | Vocal F0/uncertainty, energy/sibilance, accompaniment chroma, and isolated reference stream |
| `controls` | Input | `[B, 4]` | `[0.0, 1.0]` | `[pitch_amount, pitch_speed, high_note_support, vibrato_preserve]` |
| `delta_cents` | Output | `[B, 4000]` / `[B, 1000]` | `[-300.0, +300.0]` cents | Frame-level expressive pitch correction trajectory |
| `note_boundary_probs` | Output | `[B, 4000]` / `[B, 1000]` | `[0.0, 1.0]` | Per-frame note onset / re-articulation probability |
| `note_center_delta_cents` | Output | `[B, 4000]` / `[B, 1000]` | `[-300.0, +300.0]` cents | Per-frame target 12-TET + concert-tuning note-center offset |

## Data Pipeline and Evaluation Methodology

VoxTune trains exclusively on public vocal and multitrack corpora without relying on synthetic sinusoidal pitch errors:

1. **Empirical Residual Transplantation (`residual_bank.py`)** — Extracts real human intonation trajectories indexed by interval leap, vocal register, and note duration, augmented with physiological breath-droop, belt sharp bias, and onset scoop profiles.
2. **De-Leaked Dual-Band Accompaniment (`chroma.py`, `dataset.py`)** — Separates `C1–C3` bass root/fifth support from percussion-suppressed `C3–C6` harmonic chroma with zero ground-truth melody leakage (`melody_weight = 0.0`), paired with `18%` pure a-cappella (`zero-BGM`) dropout and `12%` zero-detune studio identity examples.
3. **Acoustic Re-Observation Loop (`acoustic_loop.py`)** — Applies phase-coherent time-varying pitch warping, room impulse responses, and accompaniment bleed before re-tracking via `torchfcpe` to capture realistic posterior entropy and octave-ambiguity cues.
4. **Counterfactual Reference Supervision (`losses.py`, `train.py`)** — Combines Stage 0 masked pitch-harmony pretraining with Stage 1 supervised contour, 1D-STFT vibrato retention, Soft-Dice onset segmentation, per-frame sink classification, and single-trunk paired counterfactual reference invariance.
5. **Zero-Sim Benchmark (`evaluate.py`)** — Evaluates unseen real amateur singing (`vocadito`) across de-leaked chordal accompaniment, pure solo (`zero-BGM`), rubato unison reference, and adversarial reference corruption regimes (sighs, harmony intervals, and cross-track bleed), gated by a `< 4.0 cents` clean studio non-degradation threshold.

## Repository Structure

```text
configs/             Declarative YAML configurations for VoxTune v2 and legacy v1.x profiles
scripts/             Turnkey v2/v1 corpus builders, training/evaluation pipelines, and CoreAI exporter
src/voxtune/
  acoustic_loop.py   Time-varying waveform pitch corruption and batched FCPE re-observation
  chroma.py          Dual-band bass/harmony chroma extraction, concert tuning, and transposition
  config.py          Typed configuration schema and runtime JSON contract serializer
  dataset.py         Multi-phrase 40 s shard packing, online detune, and counterfactual reference regimes
  evaluate.py        Unseen real-singing Zero-Sim evaluator and adversarial reference stress suite
  export.py          Static ONNX (opset 17) exporter and numerical parity verifier
  features.py        64-dim (v2) and 36/40-dim (v1.x) 100 Hz feature extractors
  losses.py          Stage 0 masked pretraining and Stage 1 expressive/counterfactual objectives
  model.py           VoxTuneNetV2 (Hourglass Conformer-RoPE) and VoxTuneNet (v1.x) implementations
  residual_bank.py   Empirical human pitch-residual bank and Zenodo vocadito loader
  train.py           AMP/EMA/torch.compile training pipeline with asynchronous checkpoint mirroring
tests/               Deterministic CPU unit, equivariance, FP16 parity, and dry-run ONNX tests
```

## Installation and Usage

```bash
# 1. Environment setup
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[all]"

# 2. Run the deterministic CPU test suite
.venv/bin/pytest -q

# 3. VoxTune v2 pipeline (dry-run parity, 64-dim corpus build, training, evaluation, and ONNX export)
.venv/bin/python scripts/run_v2_pipeline.py --config configs/voxtune_v2.yaml --dry-run
.venv/bin/python scripts/build_desim_v2_corpus.py --output data/corpus_v2 --use-fcpe
.venv/bin/python scripts/run_v2_pipeline.py \
  --config configs/voxtune_v2.yaml \
  --corpus-root data/corpus_v2 \
  --out-dir runs/voxtune_v2 \
  --use-fcpe-eval

# 4. Export an Apple 27 CoreAI FP16 (.aimodel) bundle (on macOS 27 with coreai-torch)
.venv/bin/python scripts/export_coreai.py \
  --config configs/voxtune_v2.yaml \
  --checkpoint runs/voxtune_v2/winner/best.pt \
  --out-dir runs/voxtune_v2/coreai_pack

# 5. Legacy v1.x CLI workflow (36/40-dim, 10.0 s context)
.venv/bin/voxtune train --config configs/voxtune_v1_2_cold.yaml --corpus data/desim_v1 --out runs/v1_2
.venv/bin/voxtune eval --config configs/voxtune_v1_2_cold.yaml --checkpoint runs/v1_2/best.pt --data data/vocadito
.venv/bin/voxtune export --config configs/voxtune_v1_2_cold.yaml --checkpoint runs/v1_2/best.pt --out runs/v1_2/export
```

## Licensing

VoxTune separates software source code from trained neural weights:

- **Source Code** — Licensed under the [Apache License, Version 2.0](LICENSE).
- **Pretrained Weights** — Licensed under [CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md) (`"nonCommercialOnly": true`) whenever trained on non-commercial academic singing or multitrack corpora (such as `GTSinger` or `MUSDB18-HQ`). Model weights and copyrighted audio are never committed to this repository.
