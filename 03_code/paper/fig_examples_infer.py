#!/usr/bin/env python3
"""Landslide segmentation examples for a figure (descriptive; not a Section 6 endpoint, reads nothing analyse_v3 uses).

Selection rule, fixed before any prediction is looked at:
  1. Decoders: for each encoder x fraction, the seed whose test IoU (summed per-patch counts of the final decoder,
     perpatch_v3/<enc>/test_orig_rank*.npz) is the median of the three seeds.
  2. Eligible patches: original test patches with 5-40 % mapped pixels.
  3. d = mean over the shown fractions of (per-patch IoU of I-JEPA - per-patch IoU of MAE).
  4. One patch nearest each of the percentiles 5, 20, 40, 60, 80, 95 of d, at most one patch per source tile.
     So the rows run from a patch where MAE does better to one where I-JEPA does better.
Then the chosen decoders are run on those patches (eval mode, bf16 autocast, as in eval_perpatch_v3.py) and
image, reference mask and predictions are written to one npz.
"""
import os, sys, glob, json, argparse
import numpy as np, torch

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path.insert(0, T)
import eval_perpatch_v3 as EP                     # unchanged; brings probe_v3 classes and the decoder loader

FRACS_ALL = ["p01", "p05", "p10", "p25", "p50", "p100"]
TABLE = {"ijepa_gpuh2165": f"{T}/probe_runs_v3_ijepa_gpuh2165.tsv", "mae_eff304k": f"{T}/probe_runs_v3.tsv"}


def load_counts(enc):
    ks, pf, cs = [], [], []
    for p in sorted(glob.glob(f"{T}/perpatch_v3/{enc}/test_orig_rank*.npz")):
        z = np.load(p, allow_pickle=False)
        ks.append(z["keys"]); pf.append(z["pos_frac"]); cs.append(z["counts"])
    k = np.concatenate(ks); o = np.argsort(k)
    names = json.load(open(f"{T}/perpatch_v3/{enc}/decoders.json"))
    return k[o], np.concatenate(pf)[o], np.concatenate(cs)[o], names


def iou(c):
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = tp + fp + fn
    return np.where(den > 0, tp / np.maximum(den, 1), np.nan)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default="ijepa_gpuh2165,mae_eff304k")
    ap.add_argument("--fracs", default="p01,p100")
    ap.add_argument("--lo", type=float, default=0.05); ap.add_argument("--hi", type=float, default=0.40)
    ap.add_argument("--pct", default="5,20,40,60,80,95")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    encs, fracs = a.encoders.split(","), a.fracs.split(",")
    os.makedirs(a.out, exist_ok=True)

    data, chosen = {}, {}
    for e in encs:
        k, pf, c, names = load_counts(e)
        data[e] = (k, pf, c)
        for f in fracs:
            idx = [i for i, n in enumerate(names) if n["frac"] == f]
            tot = [float(iou(c[:, i].sum(0))) for i in idx]
            order = np.argsort(tot); mid = idx[order[1]]
            chosen[(e, f)] = {"index": mid, "seed": names[mid]["seed"], "decoder": names[mid]["decoder_final"],
                              "test_iou": tot[order[1]], "seed_ious": dict(zip([names[i]["seed"] for i in idx], tot))}
    k0 = data[encs[0]][0]
    for e in encs[1:]:
        assert np.array_equal(data[e][0], k0), "per-patch keys differ between encoders"
    pf = data[encs[0]][1]
    pi = {(e, f): iou(data[e][2][:, chosen[(e, f)]["index"]]) for e in encs for f in fracs}
    d = np.nanmean(np.stack([pi[(encs[0], f)] - pi[(encs[1], f)] for f in fracs]), 0)
    elig = np.where((pf >= a.lo) & (pf <= a.hi) & np.isfinite(d))[0]
    tiles = np.array([s.split("_y")[0] for s in k0])
    picks, used = [], set()
    for p in [float(x) for x in a.pct.split(",")]:
        target = np.percentile(d[elig], p)
        for j in elig[np.argsort(np.abs(d[elig] - target), kind="stable")]:
            if tiles[j] not in used:
                picks.append((p, int(j))); used.add(tiles[j]); break
    keys = [k0[j] for _, j in picks]
    print("eligible", len(elig), "picks", keys, flush=True)

    # fetch the patches
    want, got = set(keys), {}
    for sh in sorted(glob.glob(f"{T}/probe_data_v3/test_split/test/*.tar")):
        for key, parts in EP.read_tar(sh):
            if key in want:
                got[key] = EP.decode(parts)
        if len(got) == len(want):
            break
    assert len(got) == len(want), (len(got), len(want))
    imgs = np.stack([got[k][0] for k in keys]); masks = np.stack([got[k][1] for k in keys])
    metas = [got[k][3] for k in keys]

    dev = torch.device("cuda")
    EP.DECODER_ROOTS.append("probe_outputs_v3_retrain")
    preds = {}
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float().div(255.0).to(dev)
    for e in encs:
        import csv
        row = next(r for r in csv.DictReader(open(TABLE[e]), delimiter="\t") if r["encoder"] == e)
        enc = EP.build(row["ckpt"], False, 0).encoder.to(dev).eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            feats = enc(x)
            for f in fracs:
                ch = chosen[(e, f)]
                dec, path = EP.load_decoder(e, f, ch["seed"])
                assert path == ch["decoder"], (path, ch["decoder"])
                dec = dec.to(dev).eval()
                preds[(e, f)] = (dec(feats, target_size=(x.shape[2], x.shape[3])).argmax(1) == 1).cpu().numpy()
        del enc; torch.cuda.empty_cache()

    out = {"keys": np.array(keys), "images": imgs, "masks": masks}
    rows = []
    for r, (p, j) in enumerate(picks):
        rec = {"key": keys[r], "percentile_of_d": p, "d": float(d[j]), "pos_frac": float(pf[j]), "meta": metas[r]}
        for e in encs:
            for f in fracs:
                pr = preds[(e, f)][r]; m = masks[r]
                tp, fp, fn = int((pr & m).sum()), int((pr & ~m).sum()), int((~pr & m).sum())
                rec[f"{e}|{f}"] = {"iou_stored": float(pi[(e, f)][j]),
                                   "iou_here": tp / max(tp + fp + fn, 1)}
        rows.append(rec)
    for e in encs:
        for f in fracs:
            out[f"pred__{e}__{f}"] = preds[(e, f)]
    np.savez_compressed(os.path.join(a.out, "examples.npz"), **out)
    json.dump({"rule": __doc__, "n_eligible": int(len(elig)), "d_percentiles_eligible":
               {str(q): float(np.percentile(d[elig], q)) for q in (5, 25, 50, 75, 95)},
               "share_d_positive": float((d[elig] > 0).mean()),
               "decoders": {f"{e}|{f}": chosen[(e, f)] for e in encs for f in fracs}, "rows": rows},
              open(os.path.join(a.out, "examples.json"), "w"), indent=2, default=str)
    print("FIG_EXAMPLES_DONE", flush=True)


if __name__ == "__main__":
    main()
