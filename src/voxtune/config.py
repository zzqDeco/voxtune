"""Typed VoxTune configuration, YAML I/O, and runtime JSON export."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioConfig:
    sample_rate: int = 48000
    hop_length: int = 480
    frame_rate_hz: float = 100.0
    window_frames: int = 1000
    overlap_frames: int = 200
    voicing_conf_threshold: float = 0.35
    ref_conf_threshold: float = 0.50


@dataclass
class FeaturesConfig:
    dim: int = 36
    controls_dim: int = 4
    sibilant_low_hz: float = 3800.0
    sibilant_high_hz: float = 16000.0
    voice_low_hz: float = 110.0
    voice_high_hz: float = 3200.0
    chroma_bins: int = 12
    chroma_ref_midi: float = 60.0
    chroma_offsets: list[int] = field(
        default_factory=lambda: [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6]
    )
    vel_clamp_st: float = 2.0
    acc_clamp_st: float = 2.0
    ref_delta_scale_st: float = 3.0
    ref_dropout_prob: float = 0.50


@dataclass
class ModelConfig:
    d_model: int = 192
    n_convnext_blocks: int = 6
    convnext_kernel_size: int = 7
    convnext_dilations: list[int] = field(
        default_factory=lambda: [1, 2, 4, 8, 16, 1]
    )
    ffn_mult: int = 3
    n_attn_blocks: int = 2
    n_heads: int = 6
    head_dim: int = 32
    max_delta_cents: float = 300.0
    sibilant_attenuation: float = 0.85
    dropout: float = 0.05
    factorized_head: bool = False
    soft_deadzone_cents: float = 4.5
    residual_trim_max_cents: float = 35.0
    causal_ref_adapter: bool = False
    ref_adapter_dim: int = 64
    ref_max_refine_cents: float = 110.0


@dataclass
class Stage1LossConfig:
    huber_delta_cents: float = 15.0
    vel_weight: float = 0.5
    acc_weight: float = 0.25
    vibrato_weight: float = 0.4
    boundary_weight: float = 0.5
    center_weight: float = 0.3
    dc_weight: float = 0.0
    boundary_pos_weight: float = 1.0
    boundary_dice_weight: float = 0.0


@dataclass
class Stage2LossConfig:
    chroma_weight: float = 1.0
    micro_expr_weight: float = 0.5
    idempotency_weight: float = 0.8
    identity_harm_weight: float = 2.0
    boundary_reg_weight: float = 0.1
    ref_invariance_weight: float = 0.0
    sustain_tv_weight: float = 0.0
    sustain_vel_tau_st: float = 0.08


@dataclass
class TrainingConfig:
    seed: int = 42
    stage1_epochs: int = 40
    stage2_epochs: int = 20
    batch_size: int = 16
    lr_stage1: float = 3.0e-4
    lr_stage2: float = 1.0e-4
    weight_decay: float = 1.0e-2
    grad_clip_norm: float = 1.0
    ema_decay: float = 0.995
    amp: bool = True
    identity_ratio: float = 0.25
    stage2_replay_weight: float = 0.5
    guide_ref_aug_prob: float = 0.0
    init_from_checkpoint: str | None = None
    trunk_lr_mult: float = 1.0
    deoracle_ref_prob: float = 0.0
    stage1_loss: Stage1LossConfig = field(default_factory=Stage1LossConfig)
    stage2_loss: Stage2LossConfig = field(default_factory=Stage2LossConfig)


@dataclass
class EvalConfig:
    intune_harm_gate_cents: float = 4.0
    onset_tolerance_ms: float = 50.0
    vibrato_low_hz: float = 4.0
    vibrato_high_hz: float = 8.5


@dataclass
class ExportConfig:
    opset_version: int = 17
    parity_atol: float = 5.0e-3
    static_window_frames: int = 1000


@dataclass
class VoxTuneConfig:
    schema_version: int = 1
    pack_id: str = "pitch-voxtune"
    model_version: str = "1.0.0"
    audio: AudioConfig = field(default_factory=AudioConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    export: ExportConfig = field(default_factory=ExportConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_runtime_json(self, indent: int = 2) -> str:
        """Serialize runtime contract JSON consumed by inference hosts."""
        payload = {
            "schemaVersion": self.schema_version,
            "packId": self.pack_id,
            "modelVersion": self.model_version,
            "nonCommercialOnly": True,
            "weightsLicense": "CC-BY-NC-SA-4.0",
            "codeLicense": "Apache-2.0",
            "audio": {
                "sampleRate": self.audio.sample_rate,
                "hopLength": self.audio.hop_length,
                "frameRateHz": self.audio.frame_rate_hz,
                "windowFrames": self.audio.window_frames,
                "overlapFrames": self.audio.overlap_frames,
                "voicingConfThreshold": self.audio.voicing_conf_threshold,
                "refConfThreshold": self.audio.ref_conf_threshold,
            },
            "features": {
                "dim": self.features.dim,
                "controlsDim": self.features.controls_dim,
                "sibilantLowHz": self.features.sibilant_low_hz,
                "sibilantHighHz": self.features.sibilant_high_hz,
                "voiceLowHz": self.features.voice_low_hz,
                "voiceHighHz": self.features.voice_high_hz,
                "chromaBins": self.features.chroma_bins,
                "chromaRefMidi": self.features.chroma_ref_midi,
                "chromaOffsets": list(self.features.chroma_offsets),
                "velClampSt": self.features.vel_clamp_st,
                "accClampSt": self.features.acc_clamp_st,
                "refDeltaScaleSt": self.features.ref_delta_scale_st,
            },
            "model": {
                "dModel": self.model.d_model,
                "nConvNextBlocks": self.model.n_convnext_blocks,
                "convNextKernelSize": self.model.convnext_kernel_size,
                "convNextDilations": list(self.model.convnext_dilations),
                "ffnMult": self.model.ffn_mult,
                "nAttnBlocks": self.model.n_attn_blocks,
                "nHeads": self.model.n_heads,
                "headDim": self.model.head_dim,
                "maxDeltaCents": self.model.max_delta_cents,
                "sibilantAttenuation": self.model.sibilant_attenuation,
                "factorizedHead": self.model.factorized_head,
                "softDeadzoneCents": self.model.soft_deadzone_cents,
                "causalRefAdapter": self.model.causal_ref_adapter,
                "refAdapterDim": self.model.ref_adapter_dim,
                "refMaxRefineCents": self.model.ref_max_refine_cents,
            },
            "io": {
                "inputs": {
                    "features": ["batch", self.export.static_window_frames, self.features.dim],
                    "controls": ["batch", self.features.controls_dim],
                },
                "outputs": {
                    "delta_cents": ["batch", self.export.static_window_frames],
                    "note_boundary_probs": ["batch", self.export.static_window_frames],
                    "note_center_delta_cents": ["batch", self.export.static_window_frames],
                },
            },
        }
        return json.dumps(payload, indent=indent)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> VoxTuneConfig:
        training_raw = dict(raw.get("training", {}))
        s1_raw = training_raw.pop("stage1_loss", {})
        s2_raw = training_raw.pop("stage2_loss", {})
        training = TrainingConfig(
            **training_raw,
            stage1_loss=Stage1LossConfig(**s1_raw),
            stage2_loss=Stage2LossConfig(**s2_raw),
        )
        return cls(
            schema_version=raw.get("schema_version", 1),
            pack_id=raw.get("pack_id", "pitch-voxtune"),
            model_version=raw.get("model_version", "1.0.0"),
            audio=AudioConfig(**raw.get("audio", {})),
            features=FeaturesConfig(**raw.get("features", {})),
            model=ModelConfig(**raw.get("model", {})),
            training=training,
            eval=EvalConfig(**raw.get("eval", {})),
            export=ExportConfig(**raw.get("export", {})),
        )


def load_config(path: str | Path) -> VoxTuneConfig:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return VoxTuneConfig.from_dict(data)


def save_config(cfg: VoxTuneConfig, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg.to_dict(), f, sort_keys=False)
