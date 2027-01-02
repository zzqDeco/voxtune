<div align="center">

<h1>VoxTune</h1>

<p><strong>Accompaniment- and Reference-Aware Neural Pitch Correction &amp; Note Segmentation Controller</strong></p>

<p>Glass-box 100 Hz parametric pitch trajectories for deterministic host DSP &mdash; built for the <a href="https://github.com/zzqDeco/singee"><strong>Singee</strong></a> open-source vocal studio.</p>

<p>
  <a href="https://github.com/zzqDeco/voxtune/releases/latest">
    <img src="https://img.shields.io/github/v/release/zzqDeco/voxtune?label=Release&color=6366f1&style=flat-square" alt="Latest Release" />
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/badge/Code%20License-Apache--2.0-10b981?style=flat-square" alt="Apache-2.0 Code License" />
  </a>
  <a href="WEIGHTS_LICENSE.md">
    <img src="https://img.shields.io/badge/Weights-CC%20BY--NC--SA%204.0-f59e0b?style=flat-square" alt="CC BY-NC-SA 4.0 Weights License" />
  </a>
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776ab?style=flat-square" alt="Python 3.11+" />
  <img src="https://img.shields.io/badge/Export-ONNX%2017%20%C2%B7%20Apple%2027%20CoreAI-111827?style=flat-square" alt="ONNX 17 and Apple 27 CoreAI" />
</p>

<p>
  <a href="#why-glass-box-pitch-control">Why Glass-Box?</a> &nbsp;&middot;&nbsp;
  <a href="#architecture">Architecture</a> &nbsp;&middot;&nbsp;
  <a href="#runtime-io-contract">Runtime Contract</a> &nbsp;&middot;&nbsp;
  <a href="#pretrained-model-packs">Model Zoo</a> &nbsp;&middot;&nbsp;
  <a href="#public-de-sim-data--evaluation">Data &amp; Evaluation</a> &nbsp;&middot;&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;&middot;&nbsp;
  <a href="#citation">Citation</a>
</p>

</div>

---

## Why Glass-Box Pitch Control?

Most neural vocal processing models route raw audio through a black-box vocoder or waveform synthesizer, risking metallic timbre degradation, smeared consonants, breath artifacts, and heavy edge latency. Meanwhile, rule-based pitch correctors struggle with accompaniment key ambiguity, off-440 Hz concert tuning, rubato phrasing, and expressive vibrato preservation.

**VoxTune separates musical decision-making from audio synthesis.** Operating purely on **100 Hz** (10 ms stride) acoustic feature streams, VoxTune predicts bounded, expressive pitch-correction offsets (`delta_cents`), note onset probabilities (`note_boundary_probs`), and target note-center offsets (`note_center_delta_cents`) that drive a deterministic host-application DSP resynthesizer.

| Dimension | Black-Box Neural Vocoders | Heuristic DSP Auto-Tune | **VoxTune (Neural Controller + DSP)** |
| :--- | :--- | :--- | :--- |
| **Timbre, Breaths & Diction** | Prone to vocoder artifacts | Preserved | **Fully preserved outside neural path** |
| **Key & Concert-Pitch (`A4`) Awareness** | Implicit / opaque | Manual scale selection | **12-key & continuous `A4` equivariant** |
| **Rubato Unison Guide Alignment** | Rare | Not supported | **Banded cross-attention + zero-value sink** |
| **Clean Studio Vocal Safety** | Always alters audio | Needs manual bypass | **`< 4.0 cents` median harm gate + exact zero bypass** |
| **On-Device Footprint** | Heavy / high latency | Lightweight | **Static FP16 graph (`4.77 MB` CoreAI v1.1)** |

### Key Design Properties

- **12-Key Transposition & Continuous Concert-Pitch Equivariance** — Canonicalizes vocal F0, dual-band accompaniment chroma, and reference contours into a key- and tuning-invariant representation (`A4 != 440 Hz` continuous calibration).
- **Strict Zero-Harm Safety Invariants** — Guarantees identically zero pitch displacement when `pitch_amount == 0` or on unvoiced frames, gates already in-tune studio vocals (`< 4.0 cents` median harm gate), and suppresses correction over sibilant/unvoiced segments.
- **Three-Layer Orthogonal Decoupling (`v2`)** — Isolates solo note segmentation from optional reference-track evidence so stem-separation residuals, harmony intervals, or early guide releases never trigger spurious note breaks or metallic pitch jumps.
- **Static-Graph On-Device Export** — Built exclusively from static tensor operations (`Mod`-free floor arithmetic and fixed-window attention/pooling) for deterministic deployment to **ONNX Runtime (`opset 17`)** and **Apple 27 `CoreAI` FP16 (`.aimodel`)**.

---

## Architecture

### VoxTune v2 (`VoxTuneNetV2`, 64-Dim, 40.0 s Context, ~7.3M Params)

`VoxTuneNetV2` (`configs/voxtune_v2.yaml`) processes `4,000`-frame (`40.0 s`, `800`-frame overlap) windows through a three-layer orthogonally decoupled Hourglass Conformer-RoPE topology (`100 Hz -> 50 Hz -> 100 Hz`):

```mermaid
flowchart LR
  SoloIn["Solo & BGM Stream [0..53] (100 Hz, 40.0 s)"] --> L1["Layer 1: Isolated Solo Trunk (Hourglass Conformer-RoPE + FiLM Controls)"]
  CtrlIn["User Controls [4] (amount, speed, high_note, vibrato)"] --> L1
  RefIn["Isolated Reference Stream [54..63]"] --> RefAttn["Layer 2a: RefRubatoCrossAttention (±800 ms, Circular Pitch Bias + p_sink)"]
  L1 -->|"Solo hidden state"| RefAttn
  L1 -->|"Note boundaries & glide gate"| L3["Layer 3: Expressive Factorized Contour Composer (DC + Glide + Vibrato)"]
  RefAttn -->|"Evidence (1 - p_sink)"| Lattice["Layer 2b: Equivariant 12-Pitch-Class Lattice + Bilateral Pooling"]
  L1 -->|"Harmonicity-gated chroma"| Lattice
  Lattice -->|"Target note-center offset"| L3
  L3 --> Out["Outputs: delta_cents, note_boundary_probs, note_center_delta_cents"]
  Out --> DSP["Deterministic Host DSP Resynthesizer"]
```

1. **Layer 1: Isolated Solo Singer Trunk** — Reads strictly the 54-dimensional vocal, FCPE posterior uncertainty, energy/sibilance, and dual-band accompaniment features (`[0..53]`) modulated via `FiLM` by the 4-dimensional user control vector. Note-boundary probabilities and glide gating depend exclusively on this trunk.
2. **Layer 2: Rubato Reference Alignment & Evidence-Gated 12-Pitch-Class Lattice** — A 50 Hz banded cross-attention module (`RefRubatoCrossAttention`, `±800 ms` rubato window) with pairwise circular pitch-interval bias and a learnable zero-value Null/Sink token (`p_sink`) aligns asynchronous unison guide vocals while routing harmony lines, glottal sighs, and separation bleed to the sink. Valid reference evidence (`1 - p_sink`) combines with harmonicity-gated bass/chord chroma in a transposition-equivariant 12-pitch-class scorer pooled across boundary-gated bilateral segments.
3. **Layer 3: Expressive Factorized Contour Composer** — Decomposes pitch error into sustained DC offset, transient onset/legato glide, and `4.0–8.5 Hz` vibrato modulation scaled by `pitch_amount`, `pitch_speed`, `high_note_support`, and `vibrato_preserve`.

### Legacy v1.x Compatibility (`VoxTuneNet`, 36-Dim / 40-Dim, 10.0 s Context, ~2.55M Params)

For ultra-compact deployments, `VoxTuneNet` (`configs/voxtune_v1_1_a100.yaml`, `configs/voxtune_v1_2_cold.yaml`) remains fully supported, combining six dilated `ConvNeXt-1D` blocks, two `RoPE` multi-head self-attention blocks, and the factorized physical pitch head over `1,000`-frame (`10.0 s`) windows.

---

## Runtime I/O Contract

### Tensors

| Tensor | Role | Shape (`v2` / `v1.x`) | Range / Units | Description |
| :--- | :--- | :--- | :--- | :--- |
| `features` | Input | `[B, 4000, 64]` / `[B, 1000, 36\|40]` | `float32` (100 Hz) | Vocal F0/uncertainty, energy/sibilance, dual-band chroma, and isolated reference stream |
| `controls` | Input | `[B, 4]` | `[0.0, 1.0]` | `[pitch_amount, pitch_speed, high_note_support, vibrato_preserve]` |
| `delta_cents` | Output | `[B, 4000]` / `[B, 1000]` | `[-300.0, +300.0]` cents | Frame-level expressive pitch-correction trajectory |
| `note_boundary_probs` | Output | `[B, 4000]` / `[B, 1000]` | `[0.0, 1.0]` | Per-frame note onset / re-articulation probability |
| `note_center_delta_cents` | Output | `[B, 4000]` / `[B, 1000]` | `[-300.0, +300.0]` cents | Per-frame target 12-TET + concert-tuning note-center offset |

### 64-Dimensional Feature Layout (`v2`)

| Channel Slice | Dims | Stream | Contents |
| :--- | ---: | :--- | :--- |
| `[0..9]` | `10` | Solo Trunk | Normalized MIDI, register offset, soft voicing, FCPE confidence / entropy / octave alternative, velocity, acceleration, circular `sin/cos(MIDI)` |
| `[10..13]` | `4` | Solo Trunk | Normalized log-RMS, RMS flux, sibilance probability, low-mid warmth |
| `[14..25]` | `12` | Solo Trunk | `C1–C3` bass root/fifth chroma |
| `[26..37]` | `12` | Solo Trunk | `C3–C6` percussion-suppressed harmonic chroma |
| `[38..49]` | `12` | Solo Trunk | Transposition-equivariant relative harmonic chroma centered on vocal pitch class |
| `[50..53]` | `4` | Solo Trunk | Relative bass root, relative bass color, accompaniment harmonicity, continuous `A4` concert-tuning offset |
| `[54..63]` | `10` | Isolated Ref | Guide normalized MIDI, delta MIDI, circular `sin/cos(MIDI)`, confidence, entropy, log-RMS, sibilance, velocity, harmonic affinity |

### User Control Vector (`controls`, `[B, 4]`)

| Index | Parameter | Range | Behavior |
| :---: | :--- | :--- | :--- |
| `0` | `pitch_amount` | `[0.0, 1.0]` | Master correction depth (`0.0` guarantees exact `0.0` output across all frames) |
| `1` | `pitch_speed` | `[0.0, 1.0]` | Transition responsiveness from gentle natural onset glide to tight pop lock |
| `2` | `high_note_support` | `[0.0, 1.0]` | Additional upper-register stability assistance for strained high notes |
| `3` | `vibrato_preserve` | `[0.0, 1.0]` | Preserves natural `4.0–8.5 Hz` vocal vibrato modulation while centering the mean pitch |

---

## Pretrained Model Packs

Pretrained model packs and SHA-256 manifests (`release-checksums.json`) are published on [GitHub Releases](https://github.com/zzqDeco/voxtune/releases). Model weights are never committed to Git.

| Pack / Generation | Architecture | Context | Runtime Format | Size | Download |
| :--- | :--- | :---: | :--- | ---: | :--- |
| **`pitch-voxtune` `v1.1.0`** | `VoxTuneNet` (`~2.55M`, 36-dim) | `10.0 s` | Apple 27 `CoreAI` FP16 (`.aimodel` bundle) | `4.77 MB` | [pitch-voxtune-1.1.0-coreai.tar.gz](https://github.com/zzqDeco/voxtune/releases/download/v1.1.0/pitch-voxtune-1.1.0-coreai.tar.gz) |
| **`pitch-voxtune` `v1.1.0`** | `VoxTuneNet` (`~2.55M`, 36-dim) | `10.0 s` | `ONNX Runtime` pack (`opset 17`) | `9.91 MB` | [pitch-voxtune-1.1.0-onnx.tar.gz](https://github.com/zzqDeco/voxtune/releases/download/v1.1.0/pitch-voxtune-1.1.0-onnx.tar.gz) |
| **`pitch-voxtune` `v1.1.0`** | `VoxTuneNet` (`~2.55M`, 36-dim) | `10.0 s` | Standalone `.onnx` graph | `11.29 MB` | [pitch-voxtune-1.1.0.onnx](https://github.com/zzqDeco/voxtune/releases/download/v1.1.0/pitch-voxtune-1.1.0.onnx) |
| **`VoxTune v2`** *(in development)* | `VoxTuneNetV2` (`~7.3M`, 64-dim) | `40.0 s` | Static `ONNX 17` & `CoreAI` FP16 | — | Full training & export code in repo (`configs/voxtune_v2.yaml`) |

> Verify downloaded release assets against [`release-checksums.json`](https://github.com/zzqDeco/voxtune/releases/download/v1.1.0/release-checksums.json).

---

## Public De-Sim Data & Evaluation

VoxTune trains exclusively on public vocal and multitrack corpora without relying on artificial sinusoidal detune curves:

1. **Empirical Residual Transplantation (`residual_bank.py`)** — Extracts real human intonation residual trajectories indexed by interval leap, register, and duration, augmented with physiological breath-droop, belt sharp bias, and onset scoop profiles.
2. **De-Leaked Dual-Band Accompaniment (`chroma.py`, `dataset.py`)** — Separates `C1–C3` bass root/fifth support from percussion-suppressed `C3–C6` harmonic chroma with zero ground-truth melody leakage (`melody_weight = 0.0`), paired with `18%` pure a-cappella (`zero-BGM`) dropout and `12%` zero-detune clean studio identity examples.
3. **Acoustic Re-Observation Loop (`acoustic_loop.py`)** — Applies phase-coherent time-varying pitch warping, room impulse responses, and accompaniment bleed before re-tracking via `torchfcpe` so the model learns realistic posterior entropy and octave-ambiguity cues.
4. **Counterfactual Reference Supervision (`losses.py`, `train.py`)** — Pairs Stage 0 masked pitch-harmony pretraining with Stage 1 supervised contour loss, 1D-STFT vibrato retention, Soft-Dice onset segmentation, per-frame sink classification, and single-trunk paired counterfactual invariance (`L_ref_inv` + `L_noref`).
5. **Zero-Sim Benchmark (`evaluate.py`)** — Evaluates unseen real amateur singing (`vocadito`) across four regimes—de-leaked chordal accompaniment, pure solo (`zero-BGM`), rubato unison reference, and adversarial reference corruption (sighs, harmony intervals, and separation bleed)—gated by a strict `< 4.0 cents` clean studio non-degradation threshold.

---

## Repository Structure

```text
configs/             Declarative YAML profiles for VoxTune v2 and legacy v1.x models
scripts/             Turnkey v2/v1 corpus builders, training/eval pipelines, and CoreAI exporter
src/voxtune/
  acoustic_loop.py   Time-varying waveform pitch corruption and batched FCPE re-observation
  chroma.py          Dual-band bass/harmony chroma extraction, concert tuning, and transposition
  config.py          Typed configuration schema and runtime JSON contract serializer
  dataset.py         Multi-phrase 40 s shard packing, online detune, and counterfactual reference regimes
  evaluate.py        Unseen real-singing Zero-Sim evaluator and adversarial reference stress suite
  export.py          Static ONNX (opset 17) exporter and numerical parity verifier
  features.py        64-dim (v2) and 36/40-dim (v1.x) 100 Hz feature extractors
  losses.py          Stage 0 masked pretraining and Stage 1 expressive/counterfactual objectives
  model.py           VoxTuneNetV2 (Hourglass Conformer-RoPE) and VoxTuneNet (v1.x)
  residual_bank.py   Empirical human pitch-residual bank and Zenodo vocadito loader
  train.py           AMP/EMA/torch.compile trainer with asynchronous checkpoint mirroring
tests/               Deterministic CPU unit, equivariance, FP16 parity, and dry-run ONNX tests
```

---

## Quickstart

### 1. Install & Run Deterministic CPU Tests

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[all]"
.venv/bin/pytest -q
```

### 2. VoxTune v2 Pipeline (64-Dim, 40.0 s Context)

```bash
# Fast end-to-end dry-run (checks training stages + static ONNX opset 17 parity on CPU)
.venv/bin/python scripts/run_v2_pipeline.py --config configs/voxtune_v2.yaml --dry-run

# Build the 64-dim public De-Sim corpus with FCPE re-observation
.venv/bin/python scripts/build_desim_v2_corpus.py --output data/corpus_v2 --use-fcpe

# Train, evaluate on unseen vocadito + adversarial regimes, and export ONNX
.venv/bin/python scripts/run_v2_pipeline.py \
  --config configs/voxtune_v2.yaml \
  --corpus-root data/corpus_v2 \
  --out-dir runs/voxtune_v2 \
  --use-fcpe-eval

# Export an Apple 27 CoreAI FP16 (.aimodel) bundle (on macOS 27 with coreai-torch)
.venv/bin/python scripts/export_coreai.py \
  --config configs/voxtune_v2.yaml \
  --checkpoint runs/voxtune_v2/winner/best.pt \
  --out-dir runs/voxtune_v2/coreai_pack
```

### 3. Legacy v1.x CLI Workflow (36/40-Dim, 10.0 s Context)

```bash
.venv/bin/voxtune train --config configs/voxtune_v1_2_cold.yaml --corpus data/desim_v1 --out runs/v1_2
.venv/bin/voxtune eval --config configs/voxtune_v1_2_cold.yaml --checkpoint runs/v1_2/best.pt --data data/vocadito
.venv/bin/voxtune export --config configs/voxtune_v1_2_cold.yaml --checkpoint runs/v1_2/best.pt --out runs/v1_2/export
```

---

## Ecosystem

- **[Singee](https://github.com/zzqDeco/singee)** — Local-first vocal recording, monitoring, mixing, and export app for macOS 27, iOS 27, and Android.
- **[VoxGlue](https://github.com/zzqDeco/voxglue)** — Differentiable 50 Hz neural automatic mixing controller driving a physical vocal/accompaniment console.

---

## Licensing & Dataset Provenance

VoxTune maintains a strict separation between software source code and trained neural weights:

- **Source Code** — Licensed under the **[Apache License, Version 2.0](LICENSE)**.
- **Pretrained Weights** — Licensed under **[CC BY-NC-SA 4.0](WEIGHTS_LICENSE.md)** (`"nonCommercialOnly": true`) whenever trained on non-commercial academic singing or multitrack corpora (such as `GTSinger`, `OpenSinger`, `M4Singer`, `VocalSet`, `Vocadito`, or `MUSDB18-HQ`). Model weights and copyrighted audio are never committed to this repository.

---

## Citation

If you use VoxTune in research or open-source audio tooling, please cite:

```bibtex
@software{voxtune,
  title  = {VoxTune: Accompaniment- and Reference-Aware Neural Pitch Correction Controller},
  author = {Singee Contributors},
  url    = {https://github.com/zzqDeco/voxtune},
  license = {Apache-2.0}
}
```
