#!/usr/bin/env python3
"""Section 6 item 6 (transfer): table from the counts of eval_transfer_v3.py.

Sets (Section 10, 2026-12-08 13:31):
  gdcld      every GDCLD validation sample (17,729)
  l70k_ood   Landslide70K without RLZX, without LMHLD/ydl_32 (2,025): the transfer endpoint
  l70k_er    LMHLD/ydl_32, the 297 Emilia-Romagna 2023 patches, in-domain, reported separately
Checks before anything is written: every shard key is present exactly once per decoder set, and each set has its
declared size. Metric: pooled-pixel IoU = TP/(TP+FP+FN) and F1 per decoder (counts summed over the set's patches),
then mean +- SD over decoder seeds 0-2 per encoder. Contrasts: 95 % Welch CI from analyse_v3.welch (imported,
unchanged), descriptive, as items 5 and 7 report theirs.
"""
import os, sys, io, json, glob, tarfile, argparse, statistics as st
import numpy as np

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path.insert(0, T)
from analyse_v3 import welch                     # unchanged (MD5 0ed977a2...)

ENCODERS = ["ijepa_gpuh2165", "mae_eff304k", "mae_eff226k", "ijepa_samplematch162k", "ijepa_gpuh1935",
            "jepafv_162k", "random", "mae_matched", "mae_matched_162k"]
CONTRASTS = [("ijepa_gpuh2165", "mae_eff304k"), ("ijepa_gpuh2165", "mae_matched"),
             ("ijepa_samplematch162k", "mae_matched_162k"), ("ijepa_gpuh2165", "random"), ("mae_eff304k", "random")]
EXPECT = {"gdcld": 17729, "l70k_ood": 2025, "l70k_er": 297}


def l70k_sites(shard_dir):
    site = {}
    for p in sorted(glob.glob(os.path.join(shard_dir, "*.tar"))):
        with tarfile.open(p) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".json"):
                    meta = json.loads(tf.extractfile(m).read())
                    site[m.name.split(".", 1)[0]] = (meta["dataset"], meta["site"])
    return site


def load(out, enc, ds):
    """Counts per decoder-set file group: returns list of (decoders, keys, counts)."""
    groups = sorted({os.path.basename(f).rsplit("_rank", 1)[0] for f in glob.glob(f"{out}/{enc}/{ds}*_rank*.npz")})
    res = []
    for g in groups:
        parts = [np.load(f) for f in sorted(glob.glob(f"{out}/{enc}/{g}_rank*.npz"))]
        keys = np.concatenate([p["keys"] for p in parts]); counts = np.concatenate([p["counts"] for p in parts])
        tag = g[len(ds):]
        decs = json.load(open(f"{out}/{enc}/decoders{tag}.json"))
        res.append((decs, keys, counts))
    return res


def iou_f1(c):
    tp, fp, fn = (int(x) for x in c[:3])
    return tp / (tp + fp + fn) if tp + fp + fn else float("nan"), 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{T}/transfer_v3")
    ap.add_argument("--l70k_dir", default=f"{T}/transfer_data_v3/landslide70k_test/val")
    a = ap.parse_args()
    site = l70k_sites(a.l70k_dir)
    per, S, problems = {}, {}, []
    for enc in ENCODERS:
        for ds in ("gdcld", "l70k"):
            for decs, keys, counts in load(a.out, enc, ds):
                if len(set(keys.tolist())) != len(keys):
                    problems.append(f"{enc} {ds}: duplicate keys")
                sets = {"gdcld": np.ones(len(keys), bool)} if ds == "gdcld" else {
                    "l70k_er": np.array([site[k] == ("LMHLD", "ydl_32") for k in keys]),
                    "l70k_ood": np.array([site[k] != ("LMHLD", "ydl_32") for k in keys])}
                if ds == "l70k" and set(keys.tolist()) != set(site):
                    problems.append(f"{enc} l70k: keys differ from the shards")
                for sname, sel in sets.items():
                    if int(sel.sum()) != EXPECT[sname]:
                        problems.append(f"{enc} {sname}: {int(sel.sum())} patches, expected {EXPECT[sname]}")
                    for di, d in enumerate(decs):
                        assert d["frac"] == "p100", d
                        c = counts[sel, di, :].sum(0)
                        iou, f1 = iou_f1(c)
                        per.setdefault((enc, sname), []).append(iou)
                        S[f"{enc}|{sname}|s{d['seed']}"] = {"tp": int(c[0]), "fp": int(c[1]), "fn": int(c[2]),
                                                           "tn": int(c[3]), "iou": iou, "f1": f1,
                                                           "decoder_final": d["decoder_final"]}
    if problems:
        print("CHECK FAILED, nothing written:\n  " + "\n  ".join(problems)); sys.exit(1)
    L = ["# Item 6 (transfer): final-epoch p100 decoders, pooled-pixel IoU (mean ± SD over 3 seeds)\n",
         "| Encoder | GDCLD val (17,729) | Landslide70K w/o RLZX, w/o ER (2,025) | LMHLD ydl_32, ER 2023 (297) |",
         "|---|---|---|---|"]
    for enc in ENCODERS:
        cells = []
        for s in ("gdcld", "l70k_ood", "l70k_er"):
            v = per.get((enc, s), [])
            cells.append(f"{st.mean(v):.4f} ± {st.stdev(v):.4f} (n={len(v)})" if len(v) > 1 else "–")
        L.append(f"| {enc} | " + " | ".join(cells) + " |")
    L += ["\n## Contrasts (95 % Welch CI, analyse_v3.welch, descriptive)\n",
          "| Contrast | Set | Δ IoU | 95 % CI |", "|---|---|---|---|"]
    for x, y in CONTRASTS:
        for s in ("gdcld", "l70k_ood", "l70k_er"):
            cc = welch(per[(x, s)], per[(y, s)], 0.95)
            S[f"contrast|{x}-{y}|{s}"] = cc
            L.append(f"| {x} − {y} | {s} | {cc['diff']:+.4f} | [{cc['ci_low']:+.4f}, {cc['ci_high']:+.4f}] |")
    open(os.path.join(a.out, "transfer_v3_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump(S, open(os.path.join(a.out, "transfer_v3_summary.json"), "w"), indent=1)
    print("written", a.out)


if __name__ == "__main__":
    main()
