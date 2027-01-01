# Encoder weights: I-JEPA and MAE pretrained on 20 cm aerial orthophotos of Emilia-Romagna

These are the weights of the two primary encoders compared in the paper. Both are the same vision transformer, pretrained from scratch on 4,848,151 unlabelled RGB patches (512 x 512 pixels at 0.2 m) from orthophotos of Emilia-Romagna, Italy, acquired between 1976 and 2023.

| File | Encoder | Size | SHA-256 |
|---|---|---|---|
| `ijepa_gpuh2165_encoder.safetensors` | I-JEPA (primary) | 3.47 GB | `1b52a0f478d304aa427a44d7376a347b700f95b776335cd63b8d3e9872289c3a` |
| `mae_eff304k_encoder.safetensors` | MAE (primary) | 3.47 GB | `64cf744d8e0d7e81c745d18a698ed0710363cb14d5c688b5262a97abbaf222ac` |

- **I-JEPA (primary).** Joint-embedding predictive pretraining, student encoder, snapshot at 2,165 H100 GPU-hours (step 301,851).
- **MAE (primary).** Masked-image reconstruction, encoder only (the reconstruction decoder is not included).

**What the files contain.** Encoder only, 32-bit floats, safetensors format, 389 tensors and 867,557,120 parameters per file. Optimiser state, the I-JEPA predictor and teacher, and the MAE decoder are not included.

**Architecture.** Patch 16, 512 x 512 input, width 1,280, 48 blocks, 16 heads, SwiGLU feed-forward and no attention output projection. `chronosat_encoder.py` defines the model; its classes are the ones used by the probe code in the paper.

## Use

```python
import torch
from chronosat_encoder import load_encoder

enc = load_encoder("ijepa_gpuh2165_encoder.safetensors").eval()   # needs torch and safetensors
img = torch.rand(1, 3, 512, 512)      # RGB, values in [0, 1] = 8-bit pixel / 255, no mean/std normalisation
with torch.no_grad():
    feats = enc(img)                  # 4 maps (1, 1280, 32, 32) after blocks 11, 23, 35, 47
```

In the paper the encoder was kept fixed and its four feature maps fed a UPerNet decoder. Inputs were 512 x 512 RGB patches at 0.2 m ground sampling distance. Other resolutions or sensors were not tested.

## Check a download

1. Compare the SHA-256 of each file with the table above, or with `weights_SHA256SUMS`.
2. Optionally, run `check_fingerprint.py`. It feeds the fixed input `torch.rand(2, 3, 512, 512, generator=torch.Generator().manual_seed(0))` through the encoder in fp32, with TF32 off. The mean and standard deviation of the four feature maps should match these values to within 0.1 %:

| Encoder | Stage 1 mean / SD | Stage 2 | Stage 3 | Stage 4 |
|---|---|---|---|---|
| I-JEPA (primary) | 0.018833 / 0.464470 | 0.025817 / 0.595290 | 0.102719 / 2.719344 | 0.077613 / 6.286245 |
| MAE (primary) | 0.855443 / 2.038661 | 0.701872 / 4.939562 | 0.703609 / 4.906819 | 0.676216 / 4.881860 |

The reference values were computed with torch 2.8.0+cu128 on CUDA.

## Provenance

The run names (`ijepa_gpuh2165`, `mae_eff304k`) are those of the logs and per-run results in this deposit. `MANIFEST.json` gives each source checkpoint, its checksum as recorded in the pre-registration log, and the export details. The export script `export_encoder_weights.py` checks the recorded checksum, extracts the encoder with the key mapping of the probe code, loads it with strict key checking, and requires the saved file to reproduce identical tensors and features.

## Licence

CC BY 4.0.
