#!/usr/bin/env python3
"""Make a probe checkpoint from a Trial 14 FULL-state checkpoint, in the same format as
snapshot_to_probe_ckpt.py writes from weights-only snapshots: state_dict with only student.* and
teacher.* keys, global_step, hyper_parameters, provenance. Optimiser and predictor state are dropped.
python3 fullckpt_to_probe_ckpt.py checkpoints/.../state_step070000.ckpt probe_ckpts/name.ckpt"""
import sys

import torch

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu", mmap=True, weights_only=False)
state = {k: v.clone() for k, v in ck["state_dict"].items() if k.startswith(("student.", "teacher."))}
gpu_h = None
for k, v in (ck.get("callbacks") or {}).items():
    if "BudgetAndSnapshots" in k and isinstance(v, dict):
        gpu_h = v.get("gpu_seconds", 0.0) / 3600.0
step = ck["global_step"]
torch.save({"state_dict": state, "global_step": step,
            "hyper_parameters": ck.get("hyper_parameters", {}),
            "trial14_provenance": {"source": src, "samples": step * 576, "gpu_hours": gpu_h}}, dst)
print(f"wrote {dst}: {len(state)} tensors, step {step}, {step * 576:,} samples, "
      f"{gpu_h if gpu_h is None else round(gpu_h, 1)} GPU-h")
