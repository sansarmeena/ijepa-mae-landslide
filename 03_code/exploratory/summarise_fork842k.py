#!/usr/bin/env python3
"""Exploratory fork-842k probe (Section 10, 2026-11-30): descriptive table, no test.

Test IoU at the final decoder epoch (test_final) and at the best validation epoch (test_bestval), mean +- SD over
decoder seeds 0-2, per fraction, for:
  ijepa_fork100_842k   sanity_results/ijepa_fork100_842k/<frac>_s<seed>.json   (this probe)
  ijepa_gpuh2165       probe_results_v3/ijepa_gpuh2165/...                       (pre-registered, step ~302k)
  ijepa_fork100_300k   sanity_results/ijepa_fork100_300k/p01_s<seed>.json        (fork's own 300k point, p01 only)
and fork842k - gpuh2165 per fraction (difference of means; descriptive).
"""
import os, sys, json, statistics as st

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]
SRC = {"ijepa_fork100_842k": f"{T}/sanity_results/ijepa_fork100_842k",
       "ijepa_gpuh2165": f"{T}/probe_results_v3/ijepa_gpuh2165",
       "ijepa_fork100_300k": f"{T}/sanity_results/ijepa_fork100_300k"}


def vals(enc, frac, key):
    v = []
    for s in (0, 1, 2):
        p = os.path.join(SRC[enc], f"{frac}_s{s}.json")
        if os.path.exists(p):
            v.append(json.load(open(p))[key]["iou"])
    return v


def fmt(v):
    if not v:
        return "–"
    return f"{st.mean(v):.4f} ± {st.stdev(v):.4f} (n={len(v)})" if len(v) > 1 else f"{v[0]:.4f} (n=1)"


out = sys.argv[1] if len(sys.argv) > 1 else f"{T}/sanity_results/ijepa_fork100_842k_summary"
L, S = ["# Exploratory: I-JEPA fork at 842k vs pre-registered gpuh2165 (descriptive)\n"], {}
for key in ("test_final", "test_bestval"):
    L += [f"## {key}\n", "| Fraction | fork 842k | gpuh2165 | fork 300k | 842k − gpuh2165 |", "|---|---|---|---|---|"]
    for f in FRACS:
        a, b, c = vals("ijepa_fork100_842k", f, key), vals("ijepa_gpuh2165", f, key), vals("ijepa_fork100_300k", f, key)
        d = f"{st.mean(a) - st.mean(b):+.4f}" if a and b else "–"
        S[f"{key}|{f}"] = {"fork842k": a, "gpuh2165": b, "fork300k": c}
        L.append(f"| {f} | {fmt(a)} | {fmt(b)} | {fmt(c)} | {d} |")
    L.append("")
open(out + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
json.dump(S, open(out + ".json", "w"), indent=1)
print("written", out)
