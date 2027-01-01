#!/usr/bin/env python3
"""Exactness gate for eval_transfer_v3.py: on the ORIGINAL v3 test shards (already reported, nothing new), the
wrapper's summed counts of each p100 decoder must equal test_final tp/fp/fn/tn of its probe_results_v3 JSON, with
all 71,621 keys present once. Usage: gate_transfer_wrapper.py <outroot> <encoder>
"""
import sys, glob, json, os
import numpy as np

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
out, enc = sys.argv[1], sys.argv[2]
files = sorted(glob.glob(f"{out}/{enc}/test_orig_rank*.npz"))
parts = [np.load(f) for f in files]
keys = np.concatenate([p["keys"] for p in parts]); counts = np.concatenate([p["counts"] for p in parts])
decs = json.load(open(f"{out}/{enc}/decoders.json"))
ok = len(keys) == 71621 and len(set(keys.tolist())) == 71621
print(f"{enc}: {len(files)} rank files, {len(keys)} keys, unique {len(set(keys.tolist()))}, decoders {len(decs)}")
for di, d in enumerate(decs):
    ref = json.load(open(f"{T}/probe_results_v3/{enc}/{d['frac']}_s{d['seed']}.json"))["test_final"]
    got = counts[:, di, :].sum(0).tolist()
    exp = [ref["tp"], ref["fp"], ref["fn"], ref["tn"]]
    same = got == exp
    ok &= same
    print(f"  {d['frac']} s{d['seed']}: {'EQUAL' if same else 'DIFFERENT'} got {got} ref {exp}")
print("GATE", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
