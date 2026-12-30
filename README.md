# VoxTune

**Chord- and Reference-Aware Neural Expressive Pitch Correction & Note Segmentation**

VoxTune is a standalone PyTorch training, evaluation, and export pipeline for expressive vocal pitch correction at 100 Hz (10 ms frame step at 48 kHz). It outputs:

1. `delta_cents` — expressive per-frame pitch correction in `[-300, +300]` cents.
2. `note_boundary_probs` — per-frame note onset/boundary probabilities in `[0, 1]`.
3. `note_center_delta_cents` — per-frame target note-center offset in `[-300, +300]` cents.

## VoxTune v1.1 (`v1.1.0`) Architecture (`VoxTuneNet`, 2.55M params)

- **Input**: `[B, T, 36]` float32 features at 100 Hz (`hop = 480 @ 48 kHz`, `window = 1000`, `overlap = 200`) + `[B, 4]` controls `[pitch_amount, pitch_speed, high_note_support, vibrato_preserve]`.
- **Backbone**: Linear projection → 6 dilated ConvNeXt-1D blocks (`d_model=192`, `k=7`, dilations `[1,2,4,8,16,1]`, `ffn_mult=3`) with per-block `FiLM(controls)` → 2 RoPE Multi-Head Self-Attention blocks (`n_heads=6`, `head_dim=32`, explicit matmul attention) → **Factorized Physical Pitch & Expression Head** (`soft_deadzone_cents = 4.5`, `residual_trim_max_cents = 35.0`).
- **v1.1 Training & Data Upgrades**:
  - Unambiguous DC-canonicalized De-Sim targets & phoneme-aligned reference F0 (`guide_ref_aug_prob = 0.30`).
  - Positive-weighted Dice + BCE onset loss (`boundary_pos_weight = 15.0`, `boundary_dice_weight = 0.50`).
  - Lightweight Stage-2 calibration (`4` epochs, `lr = 1.2e-5 < S1 eta_min`, `60%` supervised replay, S1 onset teacher).
- **Export-friendly**: Standard PyTorch ops only (compatible with `torch.onnx.export` opset 17 and `torch.export.export` / Apple 27 `coreai_torch`). No `F.scaled_dot_product_attention`.
- **Safety guarantees**: Exact `0.0` `delta_cents` when `pitch_amount == 0` or `voiced_mask == 0`, sibilant attenuation `(1 - 0.85 * sibilant_prob)`, and transposition-equivariant pitch-relative chroma features (`[22..33]`).

## Zero-Sim Benchmark (`v1.1.0`, `configs/voxtune_v1_1_a100.yaml`)

| Checkpoint | Note-Center MAE (Before → After c) | Frame MAE (Nat / Hard c) | Onset F1 | Vib Keep (Nat / Hard) | Wrong Snap | Studio Harm (c) | Gate (`< 4.0c`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `best_stage1` | `23.31 → 17.20` | `27.81 / 19.44` | `0.644` | `0.966 / 0.940` | `0.0114` | `0.26` | PASS |
| **`stage1_last` (shipped 🏆)** | **`23.31 → 17.14`** | **`27.71 / 19.49`** | **`0.644`** | **`0.966 / 0.941`** | **`0.0118`** | **`0.27`** | **PASS** |
| `stage2_best` | `23.31 → 17.32` | `28.12 / 19.84` | `0.644` | `0.969 / 0.942` | `0.0108` | `0.24` | PASS |

## 4-Layer De-Sim Data Design

1. **Layer 1 (`residual_bank.py`)**: `RealResidualBank` extracts empirical human pitch error trajectories from real amateur/sung takes (e.g., `vocadito`) bucketed by `(leap_semitones_bin, register_bin, duration_bin)` and transplants them onto studio targets.
2. **Layer 2 (`dataset.py`, `chroma.py`)**: GTSinger native MIDI/technique loader with score-aligned harmonic chord chroma (never random wrong-key BGM), Control vs Technique pairs, and zero-detune identity samples.
3. **Layer 3 (`acoustic_loop.py`)**: 48 kHz phase-coherent time-varying waveform pitch warp + synthetic RIR + BGM bleed + `torchfcpe` re-tracking observation loop.
4. **Layer 4 (`losses.py`, `train.py`)**: Stage 1 supervised expressive Huber + Δ/Δ² + 1D-STFT vibrato band + pos-weighted Dice onset boundary loss; Stage 2 lightweight calibration with harmonic chroma alignment, micro-expression retention, idempotency `f(p + f(p)) -> 0`, and identity zero-harm.

## Quickstart

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -e ".[all]"

# Run tests
.venv/bin/pytest -v

# Build streaming 4-layer De-Sim feature corpus
.venv/bin/python scripts/build_desim_corpus.py --output data/desim_v1

# Train VoxTune v1.1 (45 S1 + 4 S2)
.venv/bin/voxtune train --config configs/voxtune_v1_1_a100.yaml --corpus data/desim_v1 --out runs/v1_1

# Zero-Sim benchmark
.venv/bin/voxtune eval --config configs/voxtune_v1_1_a100.yaml --checkpoint runs/v1_1/best.pt --data data/vocadito

# Export static ONNX (opset 17) + runtime config JSON
.venv/bin/voxtune export --config configs/voxtune_v1_1_a100.yaml --checkpoint runs/v1_1/best.pt --out runs/v1_1/export

# Export Apple 27 CoreAI FP16 (.aimodel) pack (macOS 27)
.venv/bin/python scripts/export_coreai.py --config configs/voxtune_v1_1_a100.yaml --checkpoint runs/v1_1/best.pt --out-dir runs/v1_1/coreai_pack
```

## Licensing

- Code: **Apache-2.0** (`LICENSE`).
- Pre-trained weights (when trained on GTSinger / OpenSinger / M4Singer / VocalSet / Vocadito): **CC BY-NC-SA 4.0** (`nonCommercialOnly: true`). See [`WEIGHTS_LICENSE.md`](WEIGHTS_LICENSE.md).
