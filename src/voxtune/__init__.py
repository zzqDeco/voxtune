"""VoxTune: Chord- and Reference-Aware Neural Expressive Pitch Correction."""

from voxtune.config import VoxTuneConfig, load_config, save_config
from voxtune.features import (
    FEATURE_DIM,
    CONTROLS_DIM,
    extract_features_100hz,
    compute_relative_chroma,
    hz_to_midi,
    midi_to_hz,
)
from voxtune.model import VoxTuneNet, build_model

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "VoxTuneConfig",
    "load_config",
    "save_config",
    "FEATURE_DIM",
    "CONTROLS_DIM",
    "extract_features_100hz",
    "compute_relative_chroma",
    "hz_to_midi",
    "midi_to_hz",
    "VoxTuneNet",
    "build_model",
]
