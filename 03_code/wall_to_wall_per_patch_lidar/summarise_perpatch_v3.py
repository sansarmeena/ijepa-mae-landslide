#!/usr/bin/env python3
"""Summaries of eval_perpatch_v3.py outputs: the exactness check, Section 6 item 7, item 5 and the re-export control.

1. CHECK (before anything else is reported): for every encoder and decoder, the per-patch counts on the original
   test shards, summed, must equal test_final tp/fp/fn/tn in probe_results_v3/<enc>/<frac>_s<seed>.json, and the
   71,621 keys must be complete and unique. A mismatch is printed and makes the exit status non-zero.
2. ITEM 7: per-patch IoU = tp / (tp + fp + fn) on original test patches with 0.1 % <= pos_frac <= 10 %
   (the frozen wording "0.1-10 % mapped pixels"); per decoder: n, mean, median, quartiles, share with IoU 0;
   per encoder and fraction: mean +- SD of the three seeds' medians and means. Descriptive.
3. ITEM 5: wall-to-wall IoU, precision, recall and false-positive area per km2 from counts summed over valid pixels;
   mean +- SD over seeds; contrasts with the 95 % Welch CI of analyse_v3.welch (imported, unchanged), descriptive,
   as the analysis script reports its secondary contrasts.
4. CONTROL: test IoU on the recut shards (re-export) minus test IoU on the original shards, per decoder.
"""
import os, sys, json, glob, argparse, statistics as st
import numpy as np

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path.insert(0, T)
from analyse_v3 import welch               # unchanged (MD5 0ed977a2...)

FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]
PX_KM2 = 0.2 * 0.2 / 1e6


def load(root, enc, dataset):
    """Return keys, pos_frac, n_valid, counts[patch, decoder, 4], decoder list (frac, seed)."""
    out = []
    groups = sorted(glob.glob(os.path.join(root, enc, "decoders*.json")))
    for g in groups:
        tag = os.path.basename(g)[len("decoders"):-5]
        names = json.load(open(g))
        parts = sorted(glob.glob(os.path.join(root, enc, f"{dataset}{tag}_rank*.npz")))
        if not parts:
            continue
        z = [np.load(p) for p in parts]
        out.append((np.concatenate([a["keys"] for a in z]), np.concatenate([a["pos_frac"] for a in z]),
                    np.concatenate([a["n_valid"] for a in z]), np.concatenate([a["counts"] for a in z]), names))
    if not out:
        return None
    if len(out) == 1:
        return out[0]
    # random encoder: one group per seed, same patches; align by key and stack decoders
    base = out[0]; order0 = np.argsort(base[0])
    counts, names = [base[3][order0]], list(base[4])
    for k, pf, nv, c, nm in out[1:]:
        o = np.argsort(k); assert (k[o] == base[0][order0]).all()
        counts.append(c[o]); names += nm
    return base[0][order0], base[1][order0], base[2][order0], np.concatenate(counts, 1), names


def iou(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    return tp / np.maximum(tp + fp + fn, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root"); ap.add_argument("out_prefix")
    ap.add_argument("--encoders", nargs="+", required=True)
    ap.add_argument("--pairs", nargs="*", default=["ijepa_gpuh2165:mae_eff304k", "ijepa_gpuh2165:mae_matched",
                                                    "ijepa_samplematch162k:mae_matched_162k"])
    a = ap.parse_args()
    L, S = [], {"check": {}, "item7": {}, "item5": {}, "item5_contrasts": {}, "control": {}}
    bad = 0

    # 1. CHECK
    L.append("# Per-patch evaluation of the final decoders (Section 6 items 5 and 7)\n")
    L.append("## 1. Exactness check against probe_results_v3 test_final\n")
    L.append("| Encoder | patches | unique keys | decoders | max |count diff| | max |IoU diff| |")
    L.append("|---|---|---|---|---|---|")
    data = {}
    for enc in a.encoders:
        d = load(a.root, enc, "test_orig")
        if d is None:
            L.append(f"| {enc} | missing | | | | |"); bad += 1; continue
        keys, pf, nv, c, names = d; data[enc] = d
        tot = c.sum(0)
        md, mi = 0, 0.0
        for di, nm in enumerate(names):
            # a re-trained decoder (probe_outputs_v3_retrain) is checked against its own run's result, and its
            # test_final is compared with the original run's (decoder re-training reproducibility, reported)
            retrain = "/probe_outputs_v3_retrain/" in nm["decoder_final"]
            rdir = "probe_results_v3_retrain" if retrain else "probe_results_v3"
            r = json.load(open(os.path.join(T, rdir, enc, f"{nm['frac']}_s{nm['seed']}.json")))["test_final"]
            if retrain:
                r0 = json.load(open(os.path.join(T, "probe_results_v3", enc, f"{nm['frac']}_s{nm['seed']}.json")))["test_final"]
                S.setdefault("retrain_vs_original", {})[f"{enc}|{nm['frac']}|s{nm['seed']}"] = {
                    "iou_retrain": r["iou"], "iou_original": r0["iou"], "diff": r["iou"] - r0["iou"]}
            ref = np.array([r["tp"], r["fp"], r["fn"], r["tn"]])
            md = max(md, int(np.abs(tot[di] - ref).max()))
            mi = max(mi, abs(float(iou(tot[di])) - r["iou"]))
        ok = len(keys) == 71621 and len(set(keys.tolist())) == len(keys) and md == 0
        bad += not ok
        S["check"][enc] = {"patches": int(len(keys)), "unique": int(len(set(keys.tolist()))), "decoders": len(names),
                           "max_count_diff": md, "max_iou_diff": mi, "exact": ok}
        L.append(f"| {enc} | {len(keys)} | {len(set(keys.tolist()))} | {len(names)} | {md} | {mi:.2e} |")
    if S.get("retrain_vs_original"):
        L.append("\nRe-trained decoders (original decoder never saved): test IoU of the re-trained run minus the original run\n")
        L.append("| Decoder | IoU re-trained | IoU original | difference |")
        L.append("|---|---|---|---|")
        for k, v in sorted(S["retrain_vs_original"].items()):
            L.append(f"| {k} | {v['iou_retrain']:.4f} | {v['iou_original']:.4f} | {v['diff']:+.4f} |")
    L.append("")

    # 2. ITEM 7
    L.append("## 2. Item 7: per-patch IoU, original test patches with 0.1-10 % mapped pixels (final epoch)\n")
    L.append("Median and mean of per-patch IoU per decoder; mean +- SD over the three seeds. Descriptive.\n")
    L.append("| Encoder | Fraction | n patches | median | mean | IoU = 0 share |")
    L.append("|---|---|---|---|---|---|")
    for enc, (keys, pf, nv, c, names) in data.items():
        sel = (pf >= 0.001) & (pf <= 0.10)
        for frac in FRACS:
            idx = [i for i, nm in enumerate(names) if nm["frac"] == frac]
            pi = iou(c[sel][:, idx])                           # [patch, seed]
            med = [float(np.median(pi[:, k])) for k in range(len(idx))]
            mean = [float(pi[:, k].mean()) for k in range(len(idx))]
            zero = [float((pi[:, k] == 0).mean()) for k in range(len(idx))]
            q = [[float(np.percentile(pi[:, k], p)) for p in (10, 25, 75, 90)] for k in range(len(idx))]
            S["item7"][f"{enc}|{frac}"] = {"n": int(sel.sum()), "median": med, "mean": mean, "zero_share": zero,
                                          "q10_25_75_90": q, "seeds": [names[i]["seed"] for i in idx]}
            f = lambda v: f"{st.mean(v):.4f} ± {st.stdev(v):.4f}"
            L.append(f"| {enc} | {frac} | {int(sel.sum())} | {f(med)} | {f(mean)} | {f(zero)} |")
    L.append("")

    # 3. ITEM 5
    w2w = {enc: load(a.root, enc, "w2w") for enc in a.encoders}
    L.append("## 3. Item 5: wall-to-wall test map (non-overlapping 512 px cells, valid pixels only, final epoch)\n")
    any_w = next((v for v in w2w.values() if v is not None), None)
    if any_w is not None:
        nvalid = int(any_w[2].sum()); npos = int(any_w[3][:, 0, [0, 2]].sum())
        L.append(f"Cells {len(any_w[0])}; valid pixels {nvalid:,} ({nvalid * PX_KM2:.1f} km²); mapped pixels {npos:,} "
                 f"({100 * npos / nvalid:.2f} % of valid).\n")
        S["item5"]["_area"] = {"cells": int(len(any_w[0])), "valid_px": nvalid, "mapped_px": npos}
    L.append("| Encoder | Fraction | IoU | precision | recall | FP km² per 100 km² |")
    L.append("|---|---|---|---|---|---|")
    per = {}
    for enc, d in w2w.items():
        if d is None:
            continue
        keys, pf, nv, c, names = d; tot = c.sum(0); valid = int(nv.sum())
        for frac in FRACS:
            idx = [i for i, nm in enumerate(names) if nm["frac"] == frac]
            t = tot[idx].astype(float)
            iu = list(t[:, 0] / (t[:, 0] + t[:, 1] + t[:, 2]))
            pr = list(t[:, 0] / np.maximum(t[:, 0] + t[:, 1], 1)); rc = list(t[:, 0] / np.maximum(t[:, 0] + t[:, 2], 1))
            fpd = list(100 * t[:, 1] / valid)
            per[(enc, frac)] = iu
            S["item5"][f"{enc}|{frac}"] = {"iou": iu, "precision": pr, "recall": rc, "fp_area_per_area": fpd,
                                          "seeds": [names[i]["seed"] for i in idx], "counts": t.tolist()}
            f = lambda v: f"{st.mean(v):.4f} ± {st.stdev(v):.4f}"
            L.append(f"| {enc} | {frac} | {f(iu)} | {f(pr)} | {f(rc)} | {f(fpd)} |")
    L.append("\n### Contrasts (95 % Welch CI, analyse_v3.welch, descriptive)\n")
    L.append("| Contrast | Fraction | Mean diff | 95 % CI |")
    L.append("|---|---|---|---|")
    for pr_ in a.pairs:
        x, y = pr_.split(":")
        for frac in FRACS:
            if (x, frac) in per and (y, frac) in per:
                cc = welch(per[(x, frac)], per[(y, frac)], 0.95)
                S["item5_contrasts"][f"{x}-{y}|{frac}"] = cc
                L.append(f"| {x} − {y} | {frac} | {cc['diff']:+.4f} | {cc['ci_low']:+.4f} to {cc['ci_high']:+.4f} |")
    L.append("")

    # 4. CONTROL
    L.append("## 4. Re-export control: test IoU on recut shards minus original shards, per decoder\n")
    L.append("| Encoder | Fraction | seeds: IoU recut − original |")
    L.append("|---|---|---|")
    for enc in a.encoders:
        d = load(a.root, enc, "recut")
        if d is None or enc not in data:
            continue
        k_r, _, _, c_r, n_r = d; k_o, _, _, c_o, n_o = data[enc]
        assert sorted(k_r.tolist()) == sorted(k_o.tolist()), "recut keys differ"
        tr, to = c_r.sum(0), c_o.sum(0)
        for frac in FRACS:
            idx = [i for i, nm in enumerate(n_o) if nm["frac"] == frac]
            diffs = [float(iou(tr[i]) - iou(to[i])) for i in idx]
            S["control"][f"{enc}|{frac}"] = diffs
            L.append(f"| {enc} | {frac} | " + ", ".join(f"{v:+.4f}" for v in diffs) + " |")
    open(a.out_prefix + ".md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(S, open(a.out_prefix + ".json", "w"), indent=1)
    print("\n".join(L[:8 + len(a.encoders)]))
    print("CHECK", "PASSED" if bad == 0 else f"FAILED ({bad})")
    sys.exit(0 if bad == 0 else 4)


if __name__ == "__main__":
    main()
