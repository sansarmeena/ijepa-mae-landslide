#!/usr/bin/env python3
"""Make a probe checkpoint from a 100-pass MAE weights-only snapshot (u0386 run). The snapshot holds
{"encoder": state_dict, "decoder": state_dict, "global_step", "samples", "gpu_hours", "hparams"};
probe_v3.py reads state_dict keys prefixed "encoder.", so only the encoder is kept and prefixed.
Then checks the keys and shapes against the paper's MAE eff304k (minus its temporal Mamba tensors).
python3 mae_snapshot_to_probe_ckpt.py snapshots/mae_every20k_40k_step040000.pt probe_ckpts/name.ckpt"""
import os
import sys

import torch

REF = ("/mnt/projects/digeo/dgx/u0175/ARCHIVE_MAEJEPA_PAPER_2026-09-30/02_checkpoints/"
       "MAE_eff304k__TABLE4_multiseed_and_controls__sha256_f091988d.ckpt")
src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
prov = None
if "encoder" in ck:             # weights-only snapshot (every 20k)
    state = {"encoder." + k: v.clone() for k, v in ck["encoder"].items()}
else:                           # full Lightning state (every 5k) or an already-slim probe ckpt: keep the encoder
    prov = ck.get("trial14_provenance")
    state = {k: v.clone() for k, v in ck["state_dict"].items() if k.startswith("encoder.")}
    gpu_s = [v.get("gpu_seconds") for k, v in (ck.get("callbacks") or {}).items()
             if "BudgetAndSnapshots" in k and isinstance(v, dict)]
    ck = {"global_step": ck["global_step"], "samples": ck["global_step"] * 576,
          "gpu_hours": gpu_s[0] / 3600.0 if gpu_s and gpu_s[0] else None, "hparams": ck.get("hyper_parameters", {})}
if not os.access(REF, os.R_OK):  # u0386 cannot read the archive; the DGX-side pass does this check
    ref = None
else:
    ref = torch.load(REF, map_location="cpu", mmap=True, weights_only=False)["state_dict"]
mine = {k: tuple(v.shape) for k, v in state.items()}
if ref is None:
    ref = dict(mine)
    print("eff304k not readable here: key check skipped")
ref = {k: tuple(v.shape) for k, v in ref.items() if k.startswith("encoder.") and ".temporal." not in k}
missing, extra = sorted(set(ref) - set(mine)), sorted(set(mine) - set(ref))
bad = [k for k in set(ref) & set(mine) if ref[k] != mine[k]]
n = sum(v.numel() for v in state.values())
print(f"encoder tensors {len(state)}, params {n:,}; vs eff304k: missing {len(missing)}, extra {len(extra)}, "
      f"shape mismatches {len(bad)}")
if missing or extra or bad:
    print("missing", missing[:5], "extra", extra[:5], "shape", bad[:5])
    sys.exit("key check FAILED, nothing written")
step = ck["global_step"]
torch.save({"state_dict": state, "global_step": step, "hyper_parameters": ck.get("hparams", {}),
            "trial14_provenance": prov or {"source": src, "samples": ck.get("samples"), "gpu_hours": ck.get("gpu_hours"),
                                   "run": "u0386 trial14_mae_100pass (exploratory)"}}, dst)
print(f"wrote {dst}: step {step}, {ck.get('samples')} samples, {ck.get('gpu_hours')} GPU-h")
