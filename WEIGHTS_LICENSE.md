# VoxTune Weights & Dual-License Policy

VoxTune uses a clear separation between source code and trained model weights:

## Source Code — Apache-2.0
All source code, scripts, configuration files, documentation, and tests in this
repository are licensed under the **Apache License 2.0** (see [`LICENSE`](LICENSE)).
Commercial and non-commercial use, modification, and redistribution of the code
are permitted under the Apache-2.0 terms.

## Model Weights — CC BY-NC-SA 4.0 (When Trained on Non-Commercial Datasets)
Pre-trained weights produced by training VoxTune on non-commercial singing or
accompaniment datasets such as:
- **GTSinger** (CC BY-NC-SA 4.0)
- **MUSDB18-HQ** (academic/non-commercial research license)
- **vocadito** (CC BY 4.0 — attribution required; used strictly for evaluation/residual statistics)

are distributed separately as optional model packs with:
- License: **CC BY-NC-SA 4.0**
- Metadata flag: `"nonCommercialOnly": true`
- Explicit user-visible license and attribution acceptance required before download/use.

No model weights or copyrighted audio datasets are committed to this repository.
If you train VoxTune exclusively on permissively licensed or proprietary commercial
data, the resulting weights may be licensed under your own terms.
