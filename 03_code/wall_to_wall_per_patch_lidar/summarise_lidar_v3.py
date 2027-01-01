#!/usr/bin/env python3
"""Exploratory LiDAR subset: summary of eval_perpatch_v3.py counts on the lidar_{conf,unconf}_{LONG,EVENT} datasets.

Per encoder, fraction and seed (final-epoch decoders), from counts summed over cells:
  IoU_conf      = TP / (TP + FP + FN) on lidar_conf_<P> (GT = LiDAR-confirmed mapped pixels; unconfirmed mapped ignored)
  recall_conf   = TP / (TP + FN) on lidar_conf_<P>
  recall_unconf = TP / (TP + FN) on lidar_unconf_<P> (GT = mapped pixels the LiDAR does not confirm)
Reported as mean +- SD over seeds, plus the same 95 % Welch contrasts as items 5 and 7 (analyse_v3.welch, unchanged).
Exploratory and descriptive, as Section 6 labels it.
"""
import os, sys, json, glob, argparse, statistics as st
import numpy as np

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path.insert(0, T)
from analyse_v3 import welch
from summarise_perpatch_v3 import load            # same loader (decoder groups, random encoder seeds)

FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out_prefix")
    ap.add_argument("--encoders", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=["ijepa_gpuh2165:mae_eff304k", "ijepa_gpuh2165:mae_matched",
                                                    "ijepa_samplematch162k:mae_matched_162k"])
    a = ap.parse_args()
    L, S = ["# Exploratory LiDAR subset (final-epoch decoders)\n"], {}
    f = lambda v: f"{st.mean(v):.4f} ± {st.stdev(v):.4f}"
    for prod in ("LONG", "EVENT"):
        L.append(f"## {prod}\n")
        L.append("| Encoder | Fraction | IoU vs confirmed | recall confirmed | recall unconfirmed |")
        L.append("|---|---|---|---|---|")
        iou_by = {}
        for enc in a.encoders:
            dc = load(a.root, enc, f"lidar_conf_{prod}"); du = load(a.root, enc, f"lidar_unconf_{prod}")
            if dc is None or du is None:
                L.append(f"| {enc} | missing | | | |"); continue
            assert sorted(dc[0].tolist()) == sorted(du[0].tolist())
            tc, tu, names = dc[3].sum(0).astype(float), du[3].sum(0).astype(float), dc[4]
            assert [(n["frac"], n["seed"]) for n in names] == [(n["frac"], n["seed"]) for n in du[4]]
            if "_cells" not in S.get(prod, {}):
                S.setdefault(prod, {})["_cells"] = int(len(dc[0]))
                S[prod]["_confirmed_px"] = int(tc[0, 0] + tc[0, 2]); S[prod]["_unconfirmed_px"] = int(tu[0, 0] + tu[0, 2])
            for frac in FRACS:
                idx = [i for i, n in enumerate(names) if n["frac"] == frac]
                iou = list(tc[idx, 0] / (tc[idx, 0] + tc[idx, 1] + tc[idx, 2]))
                rc = list(tc[idx, 0] / (tc[idx, 0] + tc[idx, 2])); ru = list(tu[idx, 0] / (tu[idx, 0] + tu[idx, 2]))
                iou_by[(enc, frac)] = iou
                S[prod][f"{enc}|{frac}"] = {"iou_conf": iou, "recall_conf": rc, "recall_unconf": ru,
                                            "seeds": [names[i]["seed"] for i in idx], "decoders": [names[i]["decoder_final"] for i in idx]}
                L.append(f"| {enc} | {frac} | {f(iou)} | {f(rc)} | {f(ru)} |")
        L.append(f"\nCells {S.get(prod, {}).get('_cells')}; confirmed mapped pixels {S.get(prod, {}).get('_confirmed_px')}; "
                 f"unconfirmed mapped pixels {S.get(prod, {}).get('_unconfirmed_px')}.\n")
        L.append("| Contrast (IoU vs confirmed) | Fraction | Mean diff | 95 % CI |")
        L.append("|---|---|---|---|")
        for pr in a.pairs:
            x, y = pr.split(":")
            for frac in FRACS:
                if (x, frac) in iou_by and (y, frac) in iou_by:
                    c = welch(iou_by[(x, frac)], iou_by[(y, frac)], 0.95); S[prod][f"contrast|{x}-{y}|{frac}"] = c
                    L.append(f"| {x} − {y} | {frac} | {c['diff']:+.4f} | {c['ci_low']:+.4f} to {c['ci_high']:+.4f} |")
        L.append("")
    open(a.out_prefix + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(S, open(a.out_prefix + ".json", "w"), indent=1)
    print("written", a.out_prefix)


if __name__ == "__main__":
    main()
