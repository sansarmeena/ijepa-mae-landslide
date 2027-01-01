#!/usr/bin/env python3
"""Pre-registered analysis (PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md, Sections 6-7).

Reads probe_results_v3/<encoder>/<frac>_s<seed>.json and writes a Markdown report and a
JSON summary. Written and tested before any I-JEPA probe exists; apply it unchanged.

python3 analyse_v3.py <results_dir> <out_prefix> [--a ijepa_gpuh2165] [--b mae_eff304k]

Primary contrast: A minus B, test-set IoU at the final decoder epoch, p01 and p100,
mean of 3 seeds, Welch 97.5 % CI (95 % Bonferroni over two fractions), delta = 0.02.
"""
import argparse, glob, json, math, os, statistics as st

FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]
PRIMARY_FRACS = ["p01", "p100"]
DELTA = 0.02
N_SEEDS = 3


# ---- Student t without scipy: regularised incomplete beta (Numerical Recipes betacf)
def _betacf(a, b, x, itmax=300, eps=3e-14):
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300); h = d
    for m in range(1, itmax + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300; h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1.0 + aa / c if abs(c) > 1e-300 else 1e-300
        de = d * c; h *= de
        if abs(de - 1.0) < eps:
            break
    return h

def _ibeta(a, b, x):
    if x <= 0: return 0.0
    if x >= 1: return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1 - x) / b

def t_cdf(t, df):
    p = 0.5 * _ibeta(df / 2.0, 0.5, df / (df + t * t))
    return 1 - p if t > 0 else p

def t_ppf(q, df):
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        (lo, hi) = (mid, hi) if t_cdf(mid, df) < q else (lo, mid)
    return (lo + hi) / 2


def welch(a, b, conf):
    ma, mb = st.mean(a), st.mean(b)
    va, vb = st.variance(a), st.variance(b)
    se2 = va / len(a) + vb / len(b)
    se = math.sqrt(se2)
    df = se2 ** 2 / ((va / len(a)) ** 2 / (len(a) - 1) + (vb / len(b)) ** 2 / (len(b) - 1)) if se2 > 0 else float("inf")
    tq = t_ppf(1 - (1 - conf) / 2, df) if math.isfinite(df) else 1.959964
    d = ma - mb
    return {"mean_a": ma, "mean_b": mb, "diff": d, "se": se, "df": df, "conf": conf,
            "ci_low": d - tq * se, "ci_high": d + tq * se}


def classify(c, a_name, b_name):
    lo, hi, d = c["ci_low"], c["ci_high"], c["diff"]
    if lo > 0 and d >= DELTA:
        return f"{a_name} better"
    if hi < 0 and d <= -DELTA:
        return f"{b_name} better"
    if lo > -DELTA and hi < DELTA:
        return "practically equivalent"
    return "inconclusive"


def load(results_dir):
    data, pixels = {}, set()
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "*_s*.json"))):
        enc = os.path.basename(os.path.dirname(p))
        frac, seed = os.path.basename(p)[:-5].rsplit("_s", 1)
        r = json.load(open(p))
        data.setdefault(enc, {}).setdefault(frac, {})[int(seed)] = r
        pixels.add(r["test_final"]["pixels"])
    return data, pixels


def vals(data, enc, frac, key="test_final", metric="iou"):
    cell = data.get(enc, {}).get(frac, {})
    return [cell[s][key][metric] for s in sorted(cell)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results_dir"); ap.add_argument("out_prefix")
    ap.add_argument("--a", default="ijepa_gpuh2165"); ap.add_argument("--b", default="mae_eff304k")
    args = ap.parse_args()
    data, pixels = load(args.results_dir)
    lines, summary = [], {"pixels_check": sorted(pixels), "cells": {}, "primary": {}, "secondary": {}}
    lines.append(f"# Pre-registered analysis: {args.a} vs {args.b}\n")
    lines.append(f"Test pixels per run: {sorted(pixels)} "
                 + ("(identical in every run)" if len(pixels) == 1 else "**DIFFER BETWEEN RUNS: check before reading on**") + "\n")

    # completeness
    issues = []
    for enc in sorted(data):
        for frac in FRACS:
            n = len(data[enc].get(frac, {}))
            if n != N_SEEDS:
                issues.append(f"{enc} {frac}: {n} of {N_SEEDS} seeds")
    lines.append("Completeness: " + ("all cells have 3 seeds" if not issues else "; ".join(issues)) + "\n")

    # table of all encoders
    lines.append("## Test IoU at the final decoder epoch (mean ± SD of seeds)\n")
    lines.append("| Encoder | " + " | ".join(FRACS) + " |")
    lines.append("|---|" + "---|" * len(FRACS))
    for enc in sorted(data):
        row = []
        for frac in FRACS:
            v = vals(data, enc, frac)
            summary["cells"].setdefault(enc, {})[frac] = v
            row.append(f"{st.mean(v):.4f} ± {st.stdev(v):.4f}" if len(v) >= 2 else (f"{v[0]:.4f}" if v else "–"))
        lines.append(f"| {enc} | " + " | ".join(row) + " |")
    lines.append("")

    # primary
    lines.append(f"## Primary endpoint: {args.a} − {args.b}, final epoch, 97.5 % Welch CI, δ = {DELTA}\n")
    lines.append("| Fraction | Mean diff | 97.5 % CI | df | Outcome |")
    lines.append("|---|---|---|---|---|")
    for frac in PRIMARY_FRACS:
        a, b = vals(data, args.a, frac), vals(data, args.b, frac)
        if len(a) < 2 or len(b) < 2:
            lines.append(f"| {frac} | – | – | – | not available ({len(a)} vs {len(b)} seeds) |"); continue
        c = welch(a, b, 0.975); c["outcome"] = classify(c, args.a, args.b)
        summary["primary"][frac] = c
        lines.append(f"| {frac} | {c['diff']:+.4f} | {c['ci_low']:+.4f} to {c['ci_high']:+.4f} | {c['df']:.1f} | **{c['outcome']}** |")
    lines.append("")

    # secondary
    lines.append("## Secondary (95 % Welch CI, no correction; descriptive)\n")
    lines.append("| Contrast | Endpoint | Fraction | Mean diff | 95 % CI |")
    lines.append("|---|---|---|---|---|")
    pairs = [(args.a, args.b)] + [(e, args.b) for e in sorted(data) if e not in (args.a, args.b)] \
            + [(e, "random") for e in sorted(data) if e != "random"]
    for x, y in pairs:
        for key in ("test_final", "test_bestval"):
            for frac in FRACS:
                a, b = vals(data, x, frac, key), vals(data, y, frac, key)
                if len(a) < 2 or len(b) < 2 or (key == "test_final" and (x, y) == (args.a, args.b) and frac in PRIMARY_FRACS):
                    continue
                c = welch(a, b, 0.95)
                summary["secondary"][f"{x}-{y}|{key}|{frac}"] = c
                lines.append(f"| {x} − {y} | {key} | {frac} | {c['diff']:+.4f} | {c['ci_low']:+.4f} to {c['ci_high']:+.4f} |")
    lines.append("\nConfidence intervals describe decoder-seed variation only; each objective has one pretraining run.\n")

    with open(args.out_prefix + ".md", "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    with open(args.out_prefix + ".json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
