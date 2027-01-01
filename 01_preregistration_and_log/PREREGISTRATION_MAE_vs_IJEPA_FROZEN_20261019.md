# Pre-registered comparison: MAE vs I-JEPA for frozen-probe landslide segmentation

**Status:** approved by the author and frozen, 2026-10-19. Written while the I-JEPA pilot
(Slurm job 237594) is at its first training steps. **No I-JEPA probe result exists yet.**
Once approved, freeze this file (record its MD5 below, copy it to the DGX trial folder,
and optionally register it on OSF). From then on, any change goes in the deviation log
(Section 10) with date and reason, never in the text above it.

| Field | Value |
|---|---|
| Approved by | Sansar Raj Meena, 2026-10-19 ("approved as written") |
| Frozen copy | `PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md`: this file at approval, read-only. Its MD5 is in the `.md5` file next to it and in Section 10. Later Section 10 entries go only in this working copy |
| Copy on the DGX | `/mnt/projects/digeo/dgx/u0175/trial14_ijepa/PREREGISTRATION_MAE_vs_IJEPA.md` |

---

## 1. Question

Does a faithful I-JEPA encoder give better, equal or worse frozen-probe landslide
segmentation than an MAE encoder of identical architecture, pretrained on the same
corpus with matched compute?

This replaces the comparison in the EarthArXiv preprint (doi:10.31223/X56N4B), which was
between MAE and **JEPA-FV**, a non-standard variant with a flipped teacher view. It also
removes the preprint's evaluation weaknesses: selection on the validation tiles, no
held-out test area, best-epoch reporting and mixed probe protocols.

**What this test can and cannot say.** There is one pretraining run per objective, so
the result concerns these two pretrained encoders. Confidence intervals come from
repeated decoder runs and do not include variation between pretraining runs. The
conclusion must be worded accordingly (Section 8).

## 2. Encoders

All encoders share the ChronoSatEncoder architecture: dim 1280, 48 blocks, 16 heads,
patch 16, 512 px input, 867,557,120 parameters. Allocated GPU-hours are on H100s,
allocated GPUs × wall time.

| Role | Encoder | File (sha256 prefix) | Compute | Samples seen |
|---|---|---|---|---|
| **Primary** | I-JEPA, snapshot `gpuh2165` | `trial14_ijepa/snapshots/ijepa_gpuh2165_step*.pt` | 2,165 GPU-h, by rule | from the run |
| **Primary** | MAE eff304k | `ARCHIVE…/02_checkpoints/MAE_eff304k__TABLE4_multiseed_and_controls__sha256_f091988d.ckpt` (`f091988d`) | ≈ 2,090 GPU-h | 430–433 M |
| Baseline | Random frozen encoder, 3 seeds | new initialisation per seed | 0 | 0 |
| Secondary | MAE eff226k (the preprint's encoder) | `ARCHIVE…/MAE_eff226k__TABLE3_primary__sha256_c5e1beaa.ckpt` (`c5e1beaa`) | ≈ 1,935 GPU-h | 399–401 M |
| Secondary | I-JEPA `samplematch_jepafv162k` (step 162,000) | trial14 snapshot | from the run | 93.3 M |
| Secondary | I-JEPA `gpuh1935` | trial14 snapshot | 1,935 GPU-h | from the run |
| Continuity | JEPA-FV 162k | `ARCHIVE…/JEPA_step162k__TABLES3-5__release_copy.ckpt` | ≈ 2,165 GPU-h | 93.3 M |

`ARCHIVE…` = `/mnt/projects/digeo/dgx/u0175/ARCHIVE_MAEJEPA_PAPER_2026-09-30`.

**Why MAE eff304k, not eff226k, is primary.** It is the existing MAE checkpoint closest
to I-JEPA's compute budget. It was adopted (for the staged fine-tuning) before the
eff294k–eff374k screening, so this protocol does not choose it by a probe score. eff310k
scored highest in that screening and is therefore excluded. eff226k was chosen by an
early screening probe, so it stays secondary, for continuity with the preprint.

**I-JEPA integrity rule.** If the I-JEPA pretraining collapses (`tgt_std` or `pred_std`
below 0.05 for more than 2,000 consecutive steps) or diverges, **one** restart is
allowed. It must change only the peak learning rate (to 1.5e-4) and must be logged in
Section 10. If the restart also fails, the failure is reported as the result. No other
I-JEPA recipe change is allowed after this file is frozen.

## 3. Data: benchmark build v3, with a held-out test area

The probes use a **new build** (v3) of the RER2023 benchmark. It is produced by the
existing builder (`build_landslide_dataset_no_empty_shards.py`) with three changes:

1. **Spatial test area.**
   - Group the benchmark's 600 m CGR tiles into **6 km × 6 km blocks** (10 × 10 tiles),
     by tile-centre coordinates in EPSG:25832.
   - Sort the blocks by the MD5 hash of the string `"bx_{col}_by_{row}"`.
   - Take blocks in that order until the selected blocks hold **at least 15 %** of all
     tiles that intersect an RER2023 polygon.
   - These blocks form the **test area**. No result is looked at while making this choice.
2. **Buffer.** Exclude from training and validation every tile whose centre is within
   1,200 m (two tiles) of a test tile. In the preprint, 1,525 of the 1,540 validation
   tiles shared an edge with a training tile, and all but one shared an edge or a
   corner. The buffer ensures no test tile touches a training tile.
3. **Reproducible negatives.** Draw each tile's negative patches with a seed from
   `int(md5(tile_id), 16) & 0xffffffff` instead of Python's per-process `hash(tile_id)`.
   The old seed is why about a fifth of the negative patches differed between the
   preprint's two builds.

Everything else is unchanged from the preprint's Section 2:
- 512 × 512 patches at stride 256;
- dark-patch filter (R+G+B < 30 on more than 50 % of pixels);
- positive at ≥ 0.5 % mapped pixels;
- at most 3 negatives per positive in a tile, and 1 negative in a tile without positives.

Validation keeps the preprint's tile split, minus the test area and buffer.

| Split | Use |
|---|---|
| Training (preprint training tiles minus test area and buffer) | Decoder training; label fractions are taken from it |
| Validation (preprint validation tiles minus test area and buffer) | **Monitoring only.** Never used to choose an epoch, checkpoint or setting |
| **Test** (test-area tiles) | Primary endpoint. Each decoder run is evaluated **once**, after its final epoch |

**Label fractions.** Nested subsets of 1, 5, 10, 25, 50 and 100 % of the v3 training
shards, the first k shards in MD5-sorted shard-name order, as in the preprint (p01–p100).

**Exposure, stated rather than removed.** The 2023 CGR imagery of the test area is in
the pretraining corpus of every encoder, without labels. This is identical for all
encoders, so it does not bias the comparison. It means the test measures performance on
new *ground* within a region seen in pretraining, not on a new region. Transfer to new
events is tested separately (Section 6).

The v3 build is made, and its tile lists, pair counts and MD5 sums are recorded in
Section 10, **before any probe of any encoder is run on it**.

## 4. Probe protocol (one protocol for every run)

Taken from the preprint's probe description (`sec:probe` in `maejepa_submission/main.tex`)
and row A of its protocol table (`tab:protocols`), now used for every encoder:
- **Features:** encoder frozen; hidden states read before the final layer norm from
  blocks 12, 24, 36 and 48 (zero-indexed 11, 23, 35, 47). For I-JEPA and JEPA-FV the
  student encoder is used.
- **Decoder:** UPerNet of width 512, 38.8 M trainable parameters, BatchNorm, dropout 0.1,
  bilinear upsampling to 512 × 512.
- **Training:** AdamW with constant LR 1e-4, weight decay 0.01, gradient clipping 1.0,
  for 20 epochs of 500 steps at batch 16 per GPU on 2 GPUs (320,000 samples).
- **Loss and inputs:** cross-entropy with class weights 1 (unmapped) and 3 (landslide);
  inputs scaled to [0, 1]; no augmentation.
- **Code:** `landslide_probe_upernet.py`, as launched by
  `chronosat_fm_paper_experiments_20260524/slurm/mae_label_eff_4gpu_poddgx03.slurm`. Its
  MD5 is recorded in Section 10 before the first run. The only permitted changes are the
  data paths and the final-epoch test evaluation.
- **Seeds:** 3 decoder seeds (0, 1, 2) for every encoder at every fraction. For the
  random encoder, each seed also draws new encoder weights.
- **Batch and GPU setup:** identical for every run. The preprint mixed batch sizes and
  GPU counts between protocols; this one does not.

## 5. Metrics

Landslide-class **IoU** = TP / (TP + FP + FN), and F1, from pixel counts summed over all
evaluated patches and processes. Validation and test loaders must evaluate **every**
patch: no dropped incomplete batches, unlike the preprint's protocol A.

## 6. Endpoints

**Primary endpoint.** Test-set IoU at the **final decoder epoch (20)**, at **p01 and
p100**. Contrast: **I-JEPA `gpuh2165` minus MAE eff304k**, mean of 3 seeds.

**Secondary, all reported:**
1. The same contrast at p05, p10, p25 and p50.
2. The same contrasts at the best validation epoch, labelled as optimistic.
3. MAE eff226k, I-JEPA `samplematch_jepafv162k`, I-JEPA `gpuh1935` and JEPA-FV 162k
   against the primary encoders.
4. Every encoder against the random-encoder baseline.
5. **Wall-to-wall test map:** non-overlapping 512 px tiling of the whole test area,
   without the negative subsampling. This shows false positives at their true weight.
6. **Transfer:** the p100 decoders from Section 4, with no retraining and no epoch
   choice (final epoch only), evaluated on:
   - the GDCLD validation split, preprocessed as in the preprint;
   - Landslide70K test subsets **without** the 297 LMHLD patches of the 2023
     Emilia-Romagna event, which are in-domain;
   - those 297 LMHLD patches, reported separately.
7. Per-patch IoU distributions for test patches with 0.1–10 % mapped pixels.

**Exploratory (labelled as such):** for each encoder, IoU restricted to the mapped
pixels that the repeat-LiDAR differencing confirms as changed beyond noise, where the
LiDAR covers test tiles.

## 7. Analysis

For each primary contrast: the mean difference over 3 seeds, with a **97.5 %**
confidence interval from Welch's t. That is 95 % with a Bonferroni correction for the
two primary fractions.

**Smallest effect of interest: δ = 0.02 IoU.** It is about one third of the preprint's
MAE–JEPA-FV gap (0.05–0.07). Decoder-seed standard deviations in the preprint's repeated runs were
0.0021–0.0074, so 0.02 is well above decoder noise.

| Outcome | Rule, per fraction |
|---|---|
| **I-JEPA better** | Whole CI above 0 and mean difference ≥ +0.02 |
| **MAE better** | Whole CI below 0 and mean difference ≤ −0.02 |
| **Practically equivalent** | Whole CI inside (−0.02, +0.02) |
| **Inconclusive** | Anything else |

The analysis script is written and tested on the MAE and random-encoder results
**before** any I-JEPA probe is run. It is then applied unchanged.

## 8. Reporting rule

- All endpoints in Section 6 are reported, including null and unfavourable results.
- The conclusion names the encoders ("this I-JEPA and this MAE encoder"), not the
  objective families. It states the single pretraining run per objective and the
  in-region exposure of the test area.
- Any departure from this file is reported, with its entry from Section 10.

## 9. Order of work and compute (estimates)

1. Freeze this file. Build benchmark v3 on CPU and record its counts and MD5s.
2. Write and test the analysis script on the MAE eff304k, MAE eff226k, JEPA-FV and
   random probes. These can run while I-JEPA trains, on any free GPUs.
3. When I-JEPA reaches `gpuh2165` (about 3 weeks on 4 H100 at the JEPA-FV rate; the
   pilot will measure the real rate), probe the three I-JEPA snapshots.
4. Run the analysis unchanged and write up.

Probe compute: 7 encoder rows × 6 fractions × 3 seeds = 126 decoder runs at about
9 GPU-h each, roughly 1,100 GPU-h. That estimate scales the preprint's protocol-A job
21983 (13.9 h on 4 GPUs for six fractions). Together with I-JEPA it fits the two-month
window.

## 10. Deviation and provenance log

| Date | Entry |
|---|---|
| 2026-10-19 | I-JEPA pilot submitted as job 237594 (4 H100, `poddgx03`, no time limit). Pretraining recipe frozen in `trial14_ijepa.py`, MD5 `341e420e9be082fff16360aa2b6dad03`. |
| | [benchmark v3: test blocks, tile and pair counts, shard MD5s] |
| | [probe script MD5] |
| | [analysis script MD5, and date tested on MAE results] |
