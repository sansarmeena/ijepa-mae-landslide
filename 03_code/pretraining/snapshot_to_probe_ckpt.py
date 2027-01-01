#!/usr/bin/env python3
"""Wrap a Trial 14 weights-only snapshot as a Lightning-style checkpoint, so the
existing frozen-probe code (which loads `state_dict` keys prefixed `student.`, as
for JEPA-FV 162k) can read it unchanged.

python3 snapshot_to_probe_ckpt.py snapshots/ijepa_gpuh2165_step0XXXXX.pt probe_ckpts/ijepa_gpuh2165.ckpt
"""
import sys, torch

src, dst = sys.argv[1], sys.argv[2]
snap = torch.load(src, map_location="cpu", weights_only=False)
state = {"student." + k: v for k, v in snap["student"].items()}
state.update({"teacher." + k: v for k, v in snap["teacher"].items()})
torch.save({"state_dict": state,
            "global_step": snap["global_step"],
            "hyper_parameters": snap.get("hparams", {}),
            "trial14_provenance": {"source": src, "samples": snap["samples"],
                                   "gpu_hours": snap["gpu_hours"]}}, dst)
print(f"wrote {dst}: {len(state)} tensors, step {snap['global_step']}, "
      f"{snap['samples']:,} samples, {snap['gpu_hours']:.1f} GPU-h")
