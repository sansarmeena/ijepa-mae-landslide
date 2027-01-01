#!/usr/bin/env python3
"""Apply section 6 of TEST_PLAN_FROZEN_DINOV3_EODINO.md (v1.0, MD5 f7ca5c1a18d03a51d5eac5d664f78859).

decide() is the whole rule and works on plain IoU lists, so it is tested on made-up numbers (test_summarise_ext.py)
before any result exists. main() reads the pixel counts written by eval_transfer_ext.py, checks them, and reports
every seed. It refuses to give an outcome unless both new encoders have five valid seeds, or the missing one is
named with a reason (--no_verdict NAME=REASON: block B dropped under check 3, or fewer than five valid seeds).
"""
import argparse, glob, json, math, os, statistics as st, sys, tarfile

REF, NEW = "mae_eff304k", ["dinov3_sat_vitl", "eodino_rgb"]      # order = tie-break order (DINOv3 first)
SETS = ["gdcld", "l70k_ood"]
EXPECT = {"gdcld": 17729, "l70k_ood": 2025}
SEEDS = [0, 1, 2, 3, 4]
CONF, MARGIN, GDCLD_GUARD, FLOOR, INREGION_FLOOR = 0.975, 0.05, 0.187, 0.20, 0.318
EPS = 1e-12                                                      # thresholds are inclusive ("at least", "at most")


def welch(a, b, conf=CONF):
    """Same formula as analyse_v3.welch; scipy's t quantile. Identical values in both groups give a zero-width CI."""
    from scipy.stats import t
    va, vb = st.variance(a) / len(a), st.variance(b) / len(b)
    d, se2 = st.mean(a) - st.mean(b), va + vb
    if se2 == 0:
        return {"diff": d, "ci_low": d, "ci_high": d, "df": math.inf}
    df = se2 ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    h = float(t.ppf(1 - (1 - conf) / 2, df)) * math.sqrt(se2)
    return {"diff": d, "ci_low": d - h, "ci_high": d + h, "df": df}


def decide(iou, no_verdict=None):
    """iou[encoder][set] = five IoUs. Returns the outcome dict. no_verdict = {encoder: reason}."""
    no_verdict = dict(no_verdict or {})
    unknown = set(no_verdict) - set(NEW)
    if unknown:
        raise ValueError(f"unknown encoder in no_verdict: {unknown}")
    tested = [e for e in NEW if e not in no_verdict]
    if not tested:
        return {"outcome": None, "text": "No verdict: no new encoder has a valid result.", "no_verdict": no_verdict}
    for e in [REF] + tested:
        for s in SETS:
            v = iou.get(e, {}).get(s, [])
            if len(v) != len(SEEDS) or not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
                raise ValueError(f"{e} {s}: need five valid seeds, got {v}")
    m = {e: {s: st.mean(iou[e][s]) for s in SETS} for e in [REF] + tested}
    c = {e: {s: welch(iou[e][s], iou[REF][s]) for s in SETS} for e in tested}
    wins = [e for e in tested if all(c[e][s]["diff"] >= MARGIN - EPS and c[e][s]["ci_low"] > 0 for s in SETS)
            and m[e]["gdcld"] >= GDCLD_GUARD - EPS]
    loses = [e for e in tested if all(c[e][s]["diff"] <= -MARGIN + EPS and c[e][s]["ci_high"] < 0 for s in SETS)]
    meanD = {e: st.mean(c[e][s]["diff"] for s in SETS) for e in tested}
    meanI = {e: st.mean(m[e].values()) for e in tested}

    def best(cands, score):                                      # highest score; ties go to the earlier name in NEW
        top = max(score[e] for e in cands)
        return next(e for e in NEW if e in cands and score[e] >= top - EPS)

    r = {"tested": tested, "no_verdict": no_verdict, "means": m, "contrasts": c, "wins": wins, "loses": loses,
         "mean_D": meanD, "stage2_encoders": [REF, best(tested, meanI)], "floor_applies": False}
    if wins:
        w = best(wins, meanD)
        low = [s for s in SETS if m[w][s] < FLOOR - EPS]
        r.update(outcome=1, winner=w, floor_applies=bool(low), floor_sets=low,
                 text=f"Outcome 1: public model wins ({w}). Plan its adaptation; own pretraining pauses."
                      + (f" Floor rule: mean IoU below {FLOOR} on {', '.join(low)}, so Stage 2 comes first." if low else ""))
    elif len(loses) == len(tested):
        r.update(outcome=2, text="Outcome 2: ours wins. Stage 2 first; in parallel a plan (not a run) for pretraining "
                                 "on the larger Italian archive.")
    else:
        r.update(outcome=3, text="Outcome 3: unclear (not 'equal'). Stage 2; no pretraining.")
    return r


# ---------------------------------------------------------------- reading the counts
def prf(c):
    tp, fp, fn = (int(x) for x in c[:3])
    return {"tp": tp, "fp": fp, "fn": fn, "tn": int(c[3]), "iou": tp / (tp + fp + fn) if tp + fp + fn else math.nan,
            "precision": tp / (tp + fp) if tp + fp else math.nan, "recall": tp / (tp + fn) if tp + fn else math.nan}


def l70k_sites(shard_dir):
    site = {}
    for p in sorted(glob.glob(os.path.join(shard_dir, "*.tar"))):
        with tarfile.open(p) as tf:
            for mem in tf:
                if mem.isfile() and mem.name.endswith(".json"):
                    meta = json.loads(tf.extractfile(mem).read())
                    site[mem.name.split(".", 1)[0]] = (meta["dataset"], meta["site"])
    return site


def read_counts(root, enc, ds, n_dec=len(SEEDS), n_rank=2):
    """One group file per encoder: (decoder list, keys, counts[patch, decoder, 4]); every patch exactly once."""
    import numpy as np
    files = sorted(glob.glob(f"{root}/{enc}/{ds}_rank*.npz"))
    if not files:
        raise SystemExit(f"no counts for {enc} {ds} in {root}")
    decs = json.load(open(f"{root}/{enc}/decoders.json"))
    parts = [np.load(f) for f in files]
    if len(files) != n_rank or any("world" in p.files and int(p["world"]) != n_rank for p in parts):
        raise SystemExit(f"{enc} {ds}: {len(files)} rank files, expected {n_rank}")
    for p in parts:
        if p["counts"].shape != (len(p["keys"]), n_dec, 4) or p["counts"].dtype.kind not in "iu" or (p["counts"] < 0).any():
            raise SystemExit(f"{enc} {ds}: bad counts {p['counts'].shape} {p['counts'].dtype} for {len(p['keys'])} patches")
    keys = np.concatenate([p["keys"] for p in parts]); counts = np.concatenate([p["counts"] for p in parts])
    if len(set(keys.tolist())) != len(keys):
        raise SystemExit(f"{enc} {ds}: duplicate patches")
    if len(decs) != n_dec:
        raise SystemExit(f"{enc} {ds}: {len(decs)} decoders, expected {n_dec}")
    i = np.argsort(keys)
    return decs, keys[i], counts[i]


def same_data(enc, ds, keys, counts, rkeys, rcounts):
    """Same patches, and per patch the same NUMBER of landslide and valid pixels, as the archived MAE counts."""
    if len(keys) != len(rkeys) or (keys != rkeys).any():
        raise SystemExit(f"{enc} {ds}: patches differ from the archived counts")
    gt, n = rcounts[:, :1, 0] + rcounts[:, :1, 2], rcounts[:, :1].sum(2)
    if (counts[..., 0] + counts[..., 2] != gt).any() or (counts.sum(2) != n).any():
        raise SystemExit(f"{enc} {ds}: labels or valid pixels differ from the archived counts")
    if enc == REF and (counts[:, :3] != rcounts).any():          # check 1 again, on the final files
        raise SystemExit(f"{enc} {ds}: seeds 0-2 do not reproduce the archived counts")


def in_region(enc, root, archive):
    """Five finished probes of this encoder: right seed, 20 epochs, one checkpoint."""
    v, ck = [], set()
    for s in SEEDS:
        r = json.load(open(f"{archive if enc == REF and s < 3 else root}/{enc}/p100_s{s}.json"))
        if r["seed"] != s or r["final_epoch"] != 20:
            raise SystemExit(f"{enc} seed {s}: wrong seed or epoch in the probe result")
        v.append(r["test_final"]["iou"]); ck.add(r["ckpt"])
    if not all(math.isfinite(x) and 0 <= x <= 1 for x in v):
        raise SystemExit(f"CHECK 6 FAILED: {enc} has an invalid in-region IoU: {v}")
    if len(ck) != 1:
        raise SystemExit(f"{enc}: more than one checkpoint: {ck}")
    if enc != REF and st.mean(v) < INREGION_FLOOR:
        raise SystemExit(f"CHECK 6 FAILED: {enc} in-region {st.mean(v):.4f} < {INREGION_FLOOR}; look for a bug first")
    return v


def main():
    import numpy as np
    T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
    W = "/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines"
    ap = argparse.ArgumentParser()
    ap.add_argument("--counts", default=f"{W}/transfer"); ap.add_argument("--out", default=f"{W}/summary")
    ap.add_argument("--probe_results", default=f"{W}/probe_results")
    ap.add_argument("--l70k_dir", default=f"{T}/transfer_data_v3/landslide70k_test/val")
    ap.add_argument("--probe_archive", default=f"{T}/probe_results_v3"); ap.add_argument("--ref_counts", default=f"{T}/transfer_v3")
    ap.add_argument("--no_verdict", action="append", default=[], help="NAME=REASON")
    ap.add_argument("--check6", action="store_true", help="only the in-region check, before any transfer scoring")
    a = ap.parse_args()
    nov = dict(x.split("=", 1) for x in a.no_verdict)
    tested = [e for e in NEW if e not in nov]
    for e in nov:
        if all(os.path.exists(f"{a.probe_results}/{e}/p100_s{s}.json") for s in SEEDS):
            raise SystemExit(f"{e} has five results, so it cannot be left out")

    # check 6: in-region score against the random encoder, before any transfer score is printed
    inreg = {e: in_region(e, a.probe_results, a.probe_archive) for e in [REF] + tested}
    if a.check6:
        print("CHECK6_OK", {e: round(st.mean(v), 4) for e, v in inreg.items()}); return

    site = l70k_sites(a.l70k_dir)
    iou, rows, persite = {}, {}, {}
    for e in [REF] + tested:
        for ds in ("gdcld", "l70k"):
            decs, keys, counts = read_counts(a.counts, e, ds)
            same_data(e, ds, keys, counts, *read_counts(a.ref_counts, REF, ds, n_dec=3)[1:])
            if [d["seed"] for d in decs] != SEEDS:
                raise SystemExit(f"{e} {ds}: seeds {[d['seed'] for d in decs]}, expected {SEEDS}")
            sname = "gdcld" if ds == "gdcld" else "l70k_ood"
            if ds == "l70k":
                if set(keys.tolist()) != set(site):
                    raise SystemExit(f"{e} l70k: patches differ from the shards")
                sel = np.array([site[k] != ("LMHLD", "ydl_32") for k in keys])
            else:
                sel = np.ones(len(keys), bool)
            if int(sel.sum()) != EXPECT[sname]:
                raise SystemExit(f"{e} {sname}: {int(sel.sum())} patches, expected {EXPECT[sname]}")
            for di, d in sorted(enumerate(decs), key=lambda x: x[1]["seed"]):
                q = prf(counts[sel, di].sum(0))
                iou.setdefault(e, {}).setdefault(sname, []).append(q["iou"])
                rows.setdefault((e, sname), []).append(dict(q, seed=d["seed"]))
                if ds == "l70k":
                    for g in sorted({site[k] for k in keys[sel].tolist()}):
                        gs = np.array([site[k] == g for k in keys])
                        persite.setdefault((g, int(gs.sum())), {}).setdefault(e, []).append(prf(counts[gs, di].sum(0))["iou"])
    res = decide(iou, nov)

    f = lambda v: f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if all(map(math.isfinite, v)) else "undefined in at least one seed"
    L = ["# Frozen DINOv3 and EO-DINO: result\n", f"**{res['text']}**\n"]
    L += [f"- No verdict for {k}: {v}" for k, v in nov.items()]
    L += ["\n| Encoder | Set | IoU | Precision | Recall | IoU per seed 0-4 |", "|---|---|---|---|---|---|"]
    for (e, s), q in rows.items():
        L.append(f"| {e} | {s} | " + " | ".join(f([x[k] for x in q]) for k in ("iou", "precision", "recall"))
                 + " | " + ", ".join(f"{x['iou']:.4f}" for x in q) + " |")
    L += ["\n| Encoder | Set | Seed | IoU | Precision | Recall |", "|---|---|---|---|---|---|"]
    L += [f"| {e} | {s} | {x['seed']} | {x['iou']:.4f} | {x['precision']:.4f} | {x['recall']:.4f} |" for (e, s), q in rows.items() for x in q]
    L += ["\n| New minus mae_eff304k | Set | D | 97.5 % CI |", "|---|---|---|---|"]
    for e, cs in res.get("contrasts", {}).items():
        L += [f"| {e} | {s} | {w['diff']:+.4f} | {w['ci_low']:+.4f} to {w['ci_high']:+.4f} |" for s, w in cs.items()]
    L += ["\nContext, existing three-seed scores: ijepa_gpuh1935 0.187 (GDCLD) and 0.105 (Landslide70K).",
          "\n| In-region test (does not decide) | IoU |", "|---|---|"] + [f"| {e} | {f(v)} |" for e, v in inreg.items()]
    L += ["\n| Landslide70K site | Patches | " + " | ".join([REF] + tested) + " |", "|---|---|" + "---|" * (1 + len(tested))]
    for (g, n), d in persite.items():
        L.append(f"| {g[0]} / {g[1]} | {n} | " + " | ".join(f(d[e]) for e in [REF] + tested) + " |")
    L.append("\nIntervals cover decoder seeds only, not the choice of events.")
    os.makedirs(a.out, exist_ok=True)
    open(f"{a.out}/RESULT.md", "w", encoding="utf-8").write("\n".join(L) + "\n")
    json.dump({"decision": res, "rows": {f"{e}|{s}": q for (e, s), q in rows.items()}, "in_region": inreg},
              open(f"{a.out}/result.json", "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
