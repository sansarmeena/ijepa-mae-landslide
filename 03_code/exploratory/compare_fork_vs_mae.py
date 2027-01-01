"""EXPLORATORY, not pre-registered: 100-pass I-JEPA fork vs the matched 100-pass MAE (u0386) at the same steps,
p01 probe, seeds 0-2 (same recipe, shards, kernel and LR change; only the objective differs).
Run on podhead1: ssh dgx python3 - < compare_fork_vs_mae.py"""
import glob
import json
import statistics as st

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
PAIRS = {"40k": ("ijepa_fork100_40k", "mae_u0386_100pass_40k"),
         "110k": ("ijepa_fork100_110k_fixbranch", "mae_u0386_100pass_110k"),
         "300k": ("ijepa_fork100_300k", "mae_u0386_100pass_300k")}


def seeds(enc, root="sanity_results"):
    out = {}
    for p in sorted(glob.glob(f"{T}/{root}/{enc}/p01_s*.json")):
        j = json.load(open(p))
        out[j["seed"]] = (j["test_final"]["iou"], j["test_bestval"]["iou"])
    return out


def summary(d, i):
    v = [x[i] for x in d.values()]
    return f"{st.mean(v):.4f}" + (f" ± {st.stdev(v):.4f}" if len(v) > 1 else "") + f" (n={len(v)})"


print("EXPLORATORY - same-recipe 100-pass pair, p01 test IoU, final / best-val\n")
for step, (fork, mae) in PAIRS.items():
    f, m = seeds(fork), seeds(mae)
    print(f"== {step}")
    for name, d in (("I-JEPA fork", f), ("MAE u0386", m)):
        rows = ", ".join(f"s{s} {a:.4f}/{b:.4f}" for s, (a, b) in sorted(d.items()))
        print(f"  {name:12s} {rows}")
        if d:
            print(f"  {'':12s} mean final {summary(d, 0)}   best-val {summary(d, 1)}")
    common = sorted(set(f) & set(m))
    if common:
        df = [f[s][0] - m[s][0] for s in common]
        db = [f[s][1] - m[s][1] for s in common]
        print(f"  fork - MAE, paired by decoder seed {common}: final {st.mean(df):+.4f}, best-val {st.mean(db):+.4f}")
    print()
ref = {e: seeds(e, "probe_results_v3") for e in ("random", "mae_eff304k", "mae_eff226k")}
for e, d in ref.items():
    print(f"reference {e:12s} final {summary(d, 0)}   best-val {summary(d, 1)}")
