# Test plan: frozen DINOv3 and EO-DINO on our landslide tests

**Status:** FROZEN, version 1.0, 16 December 2026, approved by the author. Same content as draft 2, which was revised after a review by GPT-6.3-Astra, Gemini 4 Neon and Grok 4.7 (section 13). At the freeze nothing had been downloaded, coded or run, and no result existed. Checksum and time: `FREEZE_RECORD.md`. Any later change goes in a separate dated amendment file, not here.
**Type:** exploratory. It is not part of the pre-registered MAE vs I-JEPA study and changes nothing in it.

## 1. Question

Which frozen encoder gives better landslide IoU on two transfer datasets, when its decoder is trained only on our Emilia-Romagna event with a fixed recipe?

The answer guides whether we adapt a public model, plan more pretraining of our own, or first fix something other than the encoder. It does not say which encoder is best for landslides in general.

## 2. Encoders

| Name | Model | Size | Role |
|---|---|---|---|
| `dinov3_sat_vitl` | DINOv3 ViT-L/16, satellite weights (SAT-493M, 0.6 m Maxar RGB) | about 300 M | new |
| `eodino_rgb` | EO-DINO ViT-L/16, RGB adapter (about 0.44 m RGB, plus Sentinel and Landsat) | 317 M | new |
| `mae_eff304k` | our MAE | 867.6 M | **reference**: highest of our encoders on Landslide70K (0.144), and the primary MAE of the registered study |
| `ijepa_gpuh2165`, `ijepa_gpuh1935`, `random` | ours | 867.6 M | context only, existing results |

The 6.7 B-parameter DINOv3 is left out: it is a deployment question, not needed for this decision.

## 3. Test data

All of it exists and is already checksummed. No new data are needed.

| Set | Patches | Use |
|---|---|---|
| GDCLD validation split | 17,729 | **decision** |
| Landslide70K out-of-domain | 2,025 | **decision** |
| Benchmark v3 test area, Emilia-Romagna | 71,621 | secondary: in-region |
| LMHLD `ydl_32` | 297 | excluded: 32-pixel chips, not interpretable |

## 4. Probe: what stays and what changes

**Unchanged from `probe_v3.py`** (MD5 d5b37a70): training shards, UPerNet decoder 512 wide, loss weights 1 and 3, AdamW at 1e-4, 20 epochs of 500 steps, batch 16 on 2 GPUs, no augmentation, final decoder epoch, 512 x 512 input.

**Changed, because the models need it:**

| Item | Ours | DINOv3 | EO-DINO |
|---|---|---|---|
| Input scaling | [0, 1] | [0, 1], then mean 0.430, 0.411, 0.296 and SD 0.213, 0.156, 0.143 | [0, 1], then ImageNet mean and SD |
| Blocks used (counted from 0) | 11, 23, 35, 47 | 4, 11, 17, 23 | 4, 11, 17, 23 (as in its paper) |
| Final layer norm on features | no | yes | yes (the paper's normalised features) |
| Tokens dropped | none | class token and 4 registers | class token |
| Feature grid | 32 x 32 x 1,280 | 32 x 32 x 1,024 | 32 x 32 x 1,024 |
| Decoder parameters | 38.8 M | 36.7 M | 36.7 M |

These settings are fixed now and will not be tuned on any test set. The blocks must be set explicitly: the default in our code for a 24-block model is 5, 11, 17, 23.

## 5. Runs

| Block | Encoder | Labels | Decoder seeds | Runs | GPU-hours (upper estimate) |
|---|---|---|---|---|---|
| A | `dinov3_sat_vitl` | 100 % | 0-4 | 5 | 40 |
| A | `mae_eff304k` | 100 % | 3, 4 (0-2 exist) | 2 | 16 |
| B | `eodino_rgb` | 100 % | 0-4 | 5 | 40 |
| **All** | | | | **12** | **about 96** |

**Reference seeds.** Seeds 3 and 4 of `mae_eff304k` run with the **unmodified** `probe_v3.py`, so they can be pooled with seeds 0-2.

**Why five seeds.** Our transfer scores vary between seeds (SD 0.015 and 0.035 for `mae_eff304k`). If the SD is 0.035, the two-sided 97.5 % interval is about +/-0.10 with three seeds per encoder and +/-0.06 with five. Five is a fixed budget, not a guarantee: a true gain of 0.05 could still come out unclear.

**Cost.** Our own probes took about 4.0 h on 2 H100s. Two runs at a time (4 GPUs) means about 24 hours of running, plus queueing. The new encoders are about a third of the size of ours and should be faster, but that is not measured. Transfer scoring adds 4 to 10 minutes per encoder.

**Left out.** Probes with 1 % of the labels would cost about 48 GPU-hours and decide nothing here. They can follow later if a paper needs them.

## 6. Decision rule

For each new encoder and each decision set, compute D = new encoder minus `mae_eff304k`: landslide IoU from pooled pixels, mean over five seeds, two-sided 97.5 % Welch interval. The level stays at 97.5 % even if only one new encoder is tested.

| Outcome | Condition | What we do |
|---|---|---|
| **1. Public model wins** | For at least one tested new encoder: D is at least +0.05 **and** its interval is above 0, on **both** sets, **and** its GDCLD mean is at least 0.187 | Plan the adaptation of that model. Our own pretraining pauses. If both qualify, take the one with the higher mean D; on a tie, DINOv3 |
| **2. Ours wins** | For **every** tested new encoder: D is at most -0.05 **and** its interval is below 0, on **both** sets | Stage 2 first. In parallel, a plan (not a run) for pretraining on the larger Italian archive |
| **3. Unclear** | Anything else | Stage 2. No pretraining. "Unclear" is not "equal" |

**Floor rule.** In outcome 1, if the winner's mean IoU is below 0.20 on GDCLD **or** on Landslide70K, Stage 2 also comes before any adaptation. The floor is a working threshold. It does not prove what the limit is.

**Stage 2 always uses** `mae_eff304k` and the tested new encoder with the higher mean IoU over the two sets.

**Why these numbers.** 0.05 is about a third of our reference score (0.152 and 0.144): the gain we would call worth acting on. 0.187 is the best GDCLD score of any of our encoders (`ijepa_gpuh1935`). It is a guard, not the reference, because it was picked as the highest of nine. 0.20 is just above it. All are judgement calls and can be changed before the freeze, not after.

**Missing or failed runs.** A run that fails for technical reasons is repeated with the same seed. A low but valid score stays. If an encoder does not reach five valid seeds, it gets no verdict.

**What will not decide:** in-region scores, best-epoch scores, or one set alone.

## 7. Stage 2, only if the rule calls for it

Every decoder so far was trained on one region and one event. That may limit transfer more than the encoder does. Stage 2 would train the decoder on several events and test it on an event left out completely. It needs its own plan and its own check of which labelled events we can use. It should also test input scale: our 0.2 m patches are 2 to 3 times finer than the images the public models learned from, so a low score here could come from scale and not from the encoder.

**Keep one event untouched.** GDCLD and Landslide70K have already been scored for nine of our encoders, and this plan uses them again to choose a model. Any later claim about the adapted model needs an event not used here. That event is not chosen yet, and must be named before any adaptation starts.

## 8. Checks before any result counts

1. **Our own encoder through the new scorer.** It must reproduce the saved pixel counts of `mae_eff304k` seeds 0-2 exactly, on both decision sets.
2. **DINOv3 features** must match the official implementation on ten patches.
3. **EO-DINO package.** It is an ArcGIS deep learning package (`EO-DINO.dlpk`, 1.17 GB). Confirm that the weights open in plain PyTorch, that every key loads, and that the RGB adapter is the one used. Check for register tokens. Features must match the package's own forward pass on ten patches. If it cannot run outside ArcGIS, block B is dropped before any EO-DINO score exists. The decision then rests on DINOv3 alone, and this is reported.
4. **Geometry.** Drop the right tokens and keep row and column order, checked on one image with a visible landmark.
5. **Smoke run:** 50 steps, finite loss, both transfer sets readable.
6. **Sanity floor.** If a new encoder scores below our random encoder in-region (0.318 at 100 % of labels), stop and look for a bug before reading its transfer scores.

Checks 1-5 use no new-encoder test score. If a check cannot be resolved, that encoder gets no verdict.

## 9. Reporting

- All runs are reported, including failures. No encoder is dropped for a low score.
- Main table: IoU, precision and recall on both decision sets, mean and SD over seeds, with every seed listed. The comparison with `ijepa_gpuh1935` is reported beside it.
- Landslide70K is also reported per site. GDCLD metadata give the tile but not the event, so a per-event split needs a lookup first.
- Intervals cover decoder seeds only, not the choice of events.

**Limits to state**
- This is a comparison of finished models. They differ in size, data, resolution and compute, so it cannot say why one is better.
- Our encoders saw the Emilia-Romagna test area without labels. Whether DINOv3 or EO-DINO saw any of our test sites is unknown.
- The public models were trained at about 0.44-0.6 m, and our patches are 0.2 m. We feed them at native size.
- Our transfer scores were known when this plan was written.

## 10. Where it runs and where files go

- DGX `shared-dgx` (poddgx05), account `dgxdigeo`, 2 GPUs per run, at most 2 runs at once.
- New folder: `/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/`, for weights, code, logs, caches and TMPDIR. Nothing goes to `/tmp` or home.
- **Results stay outside `trial14_ijepa/probe_results_v3/`**, because `analyse_v3.py` reads every folder there. The two extra `mae_eff304k` seeds never enter the registered analysis.
- Downloads and unpacking run as Slurm jobs, never on the login node.

**Code to write**
1. `probe_ext.py`: copy of `probe_v3.py` with a switch for the two new encoders.
2. `eval_transfer_ext.py`: copy of the transfer scorer. The current one is fixed to seeds 0-2 and to our encoder class.
3. `summarise_ext.py`: applies section 6 and prints the outcome. Tested on made-up numbers before any result exists.

## 11. Order of work

1. The author approves or changes this plan. Then freeze it.
2. The author gets the two models (section 12).
3. Write the code and pass the checks in section 8. The council reviews the code before it runs and the results before the verdict.
4. Run block A, then B. Apply the rule only once both are complete, or B has been dropped under check 3.
5. Report the outcome and the next step.

## 12. Needed from the author

1. **Approval of the rule**, especially the 0.05, 0.187 and 0.20 thresholds.
2. **DINOv3 access.** Request it and accept the terms with your own Hugging Face or Meta account: https://huggingface.co/facebook/dinov3-vitl16-pretrain-sat493m
3. **EO-DINO download** with your own ArcGIS sign-in: https://www.arcgis.com/home/item.html?id=6cfabf212c8a42b7ac561a63da4f5161

## 13. Council review of draft 1 (16 December 2026)

All three said: revise, then freeze. Full answers: `council/step1_plan/COUNCIL_REPORT.md`.

| Point | Raised by | Decision |
|---|---|---|
| "Both encoders" has no meaning if EO-DINO is dropped | all | Fixed: "every tested new encoder" |
| The floor cancelled outcome 2, and "on either set" was ambiguous | Astra (first), Gemini and Grok (second) | Fixed: section 6 |
| 1 % label runs decide nothing | all | Removed, saving about 48 GPU-hours |
| 0.05 was described as detectable with five seeds | Astra, Grok | Wording corrected |
| Extra MAE seeds must use the original training code | Gemini | Added |
| EO-DINO needs a forward-pass and token check | Gemini, Grok | Added |
| Best own GDCLD score is 0.187, not 0.152 | Gemini, Grok | Added as a guard. Grok's version, the best of our encoders per set, was not used: it picks the highest of nine noisy scores |
| One-event decoders cannot justify "stop pretraining" | Grok | Softened to "pauses" |
| Use blocks 5, 11, 17, 23 | Astra | Not used: the EO-DINO paper uses 4, 11, 17, 23, and Gemini and Grok agree |
| Lower the level to 95 % if one encoder is tested | Gemini | Not used: the level stays fixed |
| Native 0.2 m input may be unfair to the public models | Gemini | Stated, and moved to Stage 2 |
| Name the untouched event before the freeze | Grok | Required before adaptation instead: this test does not use it |

## Sources

- Our probe, transfer scores and run times: `probe_v3.py`, Section 10 rows of 9 December 2026, and the saved probe results.
- DINOv3: Hugging Face model card and the GitHub README (input scaling). EO-DINO: arXiv 2612.18500 (sections 5.1, B, C) and its ArcGIS item record.
