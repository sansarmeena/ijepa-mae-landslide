"""EXPLORATORY, descriptive only: the finished u0386 100-pass MAE against the published MAEs and random,
protocol A, all six fractions, decoder seeds 0-2. Test IoU at the final decoder epoch and at the best validation
epoch, mean +- SD over seeds, and the u0386 - reference difference paired by decoder seed. No test, no delta.
usage:  ssh dgx python3 - < compare_mae_vs_published.py"""
import json
import os
import statistics as st

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
NEW = ("mae_u0386_100pass_842k", f"{T}/sanity_results")
REFS = [("mae_eff304k", f"{T}/probe_results_v3"), ("mae_eff226k", f"{T}/probe_results_v3"),
        ("random", f"{T}/probe_results_v3")]
FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]


def load(enc, root, frac):
    out = {}
    for s in range(3):
        p = f"{root}/{enc}/{frac}_s{s}.json"
        if os.path.exists(p):
            j = json.load(open(p))
            out[s] = ((j.get("test_final") or {}).get("iou"), (j.get("test_bestval") or {}).get("iou"))
    return out


def ms(v):
    v = [x for x in v if x is not None]
    if not v:
        return "   -          "
    return f"{st.mean(v):.4f} ± {st.stdev(v) if len(v) > 1 else 0:.4f} (n={len(v)})"


print("EXPLORATORY - finished u0386 MAE (842k) vs published MAEs, protocol A test IoU, final / best-val\n")
for f in FRACS:
    print(f"== {f}")
    new = load(*NEW, f)
    rows = [(NEW[0], new)] + [(e, load(e, r, f)) for e, r in REFS]
    for e, d in rows:
        print(f"  {e:24s} final {ms([d[s][0] for s in d])}   best-val {ms([d[s][1] for s in d])}")
    for e, r in REFS:
        ref = load(e, r, f)
        both = sorted(set(new) & set(ref))
        if both:
            df = [new[s][0] - ref[s][0] for s in both if new[s][0] is not None and ref[s][0] is not None]
            db = [new[s][1] - ref[s][1] for s in both if new[s][1] is not None and ref[s][1] is not None]
            print(f"  u0386 - {e:16s} paired by seed {both}: final {st.mean(df):+.4f}, best-val {st.mean(db):+.4f}")
    print()
