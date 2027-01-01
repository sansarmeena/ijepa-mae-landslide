# Pre-registered comparison of I-JEPA and MAE for landslide mapping

Code, frozen pre-registration, study log, benchmark split manifests, and encoder loader for:

> **Pre-registered comparison of I-JEPA and MAE for landslide mapping: Regional performance and transfer to new events**  
> Sansar Raj Meena, Xiaochuan Tang, Devika Jain, Fausto Guzzetti, and Filippo Catani  
> *EarthArXiv preprint (2026)* — [https://doi.org/10.31223/x5f539](https://doi.org/10.31223/x5f539)  
> *Note: This is a preprint and has not yet been peer reviewed.*

[![Preprint](https://img.shields.io/badge/EarthArXiv-10.31223%2Fx5f539-blue)](https://doi.org/10.31223/x5f539)
[![Zenodo](https://img.shields.io/badge/Zenodo-Weights%20%26%20Results-0284c7)](https://doi.org/10.5281/zenodo.25502475)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

---

## Overview

We trained 867.6M-parameter Vision Transformers (`ChronoSatEncoder`, depth 48, width 1280, patch 16) without labels on **4,848,151** very-high-resolution (20 cm RGB) aerial orthophoto patches from Emilia-Romagna, Italy, under two self-supervised paradigms at matched GPU compute:

- **MAE (`MAE-304k` / `mae_eff304k`):** masked pixel reconstruction (~2,090 H100-hours).
- **I-JEPA (`I-JEPA-302k` / `ijepa_gpuh2165`):** block-masked latent representation prediction (2,165 H100-hours).

The evaluation protocol, held-out test area, endpoints, and Welch-interval decision rule were frozen on **19 October 2026** before any I-JEPA probe result existed (`01_preregistration_and_log/PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md`, MD5 `1266e3de26f359dce31d601cf2e93a0b`).

### Headline results (frozen-encoder UPerNet probe, 3 seeds, final epoch)

| Evaluation | I-JEPA (`ijepa_gpuh2165`) | MAE (`mae_eff304k`) | Outcome |
|---|---:|---:|---|
| In-region held-out test, **100% labels (`p100`)** | **0.507 IoU** | 0.423 IoU | **I-JEPA better** (+0.085, 97.5% CI +0.031 to +0.138) |
| In-region held-out test, **1% labels (`p01`)** | 0.451 IoU | 0.281 IoU | Inconclusive (+0.170, 97.5% CI −0.046 to +0.386) |
| Wall-to-wall test map (`p100`) | **0.471 IoU** | 0.366 IoU | Lower false positives (1.40 vs 2.33 km² / 100 km²) |
| LiDAR-confirmed pixels (`p100`, exploratory) | **0.389 IoU** | 0.225 IoU | I-JEPA higher |
| **Transfer to new events — GDCLD** | 0.082 IoU | **0.152 IoU** | **Order reverses** (all encoders poor) |
| **Transfer to new events — Landslide70K** | 0.066 IoU | **0.144 IoU** | **Order reverses** (all encoders poor) |

**Scope & caveats:**
- This is one pretraining run per method with distinct recipes; it does **not** prove I-JEPA beats MAE in general.
- In-region advantage does **not** carry over to new landslide events elsewhere (all tested encoders score 0.02–0.19 IoU out-of-region).
- Recipe-matched MAE (`mae_matched`, Amendment A1) failed to beat a random encoder at the final epoch.
- Earlier ChronoSat study (*EarthArXiv*, [`10.31223/x56n4b`](https://doi.org/10.31223/x56n4b)) compared MAE against a flipped-view JEPA variant (`JEPA-FV`, not faithful I-JEPA); its weights are archived separately at [`10.5281/zenodo.22046362`](https://doi.org/10.5281/zenodo.22046362).

---

## Repository structure

| Folder | Contents |
|---|---|
| `01_preregistration_and_log/` | Frozen pre-registration (`..._FROZEN_20261019.md` + `.md5`), working copy with full append-only Section 10 log, and public-encoder test plan |
| `02_benchmark_v3_splits/` | Tile assignments, shard manifests, MD5 lists, label-fraction splits (`p01`–`p100`), wall-to-wall, LiDAR-subset, GDCLD, and Landslide70K indices |
| `03_code/` | Full codebase by stage: `pretraining/`, `benchmark/`, `probe/`, `analysis/`, `wall_to_wall_per_patch_lidar/`, `transfer/`, `five_seeds/`, `exploratory/`, `public_encoders/`, `paper/` |
| `weights/` | `chronosat_encoder.py` (model definition & loader), `check_fingerprint.py`, `export_encoder_weights.py`, `MANIFEST.json`, `README_WEIGHTS.md`, `SHA256SUMS` |

### Large files (archived on Zenodo, CC BY 4.0)

The full archival deposit is at **[https://doi.org/10.5281/zenodo.25502475](https://doi.org/10.5281/zenodo.25502475)**, including:
- `ijepa_gpuh2165_encoder.safetensors` (3.47 GB) — primary I-JEPA encoder (`I-JEPA-302k`)
- `mae_eff304k_encoder.safetensors` (3.47 GB) — primary MAE encoder (`MAE-304k`)
- `04_results.zip` (219 MB) — every per-run probe JSON, pixel count, transfer evaluation, and figure table

Verify a downloaded weights file with:
```bash
python weights/check_fingerprint.py ijepa_gpuh2165_encoder.safetensors
```

### Data sources (not redistributed)

- **Aerial imagery:** Regione Emilia-Romagna May 2023 emergency orthophotos (CGR, 0.2 m RGB, ImageServer `public/Cgr_emg_202305_RGB`).
- **Labels & transfer benchmarks:** RER2023 landslide inventory, GDCLD, and Landslide70K (available from their original publishers; exact inputs identified by MD5 in `02_benchmark_v3_splits/`).

*Note:* Scripts in `03_code/` retain their original HPC paths so file checksums match `03_code/CODE_MD5_vs_LOG.tsv` and the Zenodo archive verbatim.

---

## Citation

```bibtex
@article{meena2026ijepamae,
  title   = {Pre-registered comparison of I-JEPA and MAE for landslide mapping: Regional performance and transfer to new events},
  author  = {Meena, Sansar Raj and Tang, Xiaochuan and Jain, Devika and Guzzetti, Fausto and Catani, Filippo},
  journal = {EarthArXiv},
  year    = {2026},
  doi     = {10.31223/x5f539}
}
```

## License

All files in this repository and the accompanying Zenodo record (`10.5281/zenodo.25502475`) are released under **CC BY 4.0** (`LICENSE`).
