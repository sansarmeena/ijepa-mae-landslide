#!/usr/bin/env python3
"""Tables for the comparison paper, from the 162 local probe JSONs.

Uses analyse_v3.py's own load/vals/welch/classify (imported, not copied), so every
number matches the pre-registered analysis logged in Section 10 (rows of 2026-11-16 20:51
and 2026-11-17 10:13). Writes paper_tables.md next to this script.

python paper_comparison/make_paper_tables.py   (run from ijepa_retrain/)
"""
import os, sys, statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import analyse_v3 as A  # noqa: E402

RES = os.path.join(os.path.dirname(HERE), "preprint_compare", "probe_results_v3")
ORDER = ["ijepa_gpuh2165", "mae_eff304k", "mae_eff226k", "ijepa_samplematch162k",
         "ijepa_gpuh1935", "jepafv_162k", "mae_matched", "mae_matched_162k", "random"]
PAIRS = [("ijepa_gpuh2165", "mae_eff304k", "primary"),
         ("ijepa_gpuh2165", "mae_matched", "A1 primary"),
         ("ijepa_samplematch162k", "mae_matched_162k", "A1 secondary"),
         ("ijepa_gpuh2165", "mae_eff226k", "item 3"),
         ("jepafv_162k", "mae_eff304k", "item 3"),
         ("ijepa_gpuh2165", "random", "item 4"),
         ("mae_eff304k", "random", "item 4")]


def cell(v):
    return f"{st.mean(v):.3f} ± {st.stdev(v):.3f}"


def main():
    data, pixels = A.load(RES)
    assert len(pixels) == 1, pixels
    for e in ORDER:
        for f in A.FRACS:
            assert len(A.vals(data, e, f)) == 3, (e, f)
    out = [f"# Paper tables (from {RES}; test pixels per run {sorted(pixels)[0]:,})\n"]
    for key, title in (("test_final", "final decoder epoch (pre-registered)"),
                       ("test_bestval", "best validation epoch (optimistic)")):
        out.append(f"## Test IoU, {title}, mean ± SD of 3 decoder seeds\n")
        out.append("| Encoder | " + " | ".join(A.FRACS) + " |")
        out.append("|---|" + "---|" * len(A.FRACS))
        for e in ORDER:
            out.append(f"| {e} | " + " | ".join(cell(A.vals(data, e, f, key)) for f in A.FRACS) + " |")
        out.append("")
    out.append("## Contrasts, final epoch (97.5 % CI at p01/p100 for the two registered families, else 95 %)\n")
    out.append("| Contrast | Role | Fraction | Δ IoU | CI | Outcome |")
    out.append("|---|---|---|---|---|---|")
    for a, b, role in PAIRS:
        for f in A.FRACS:
            conf = 0.975 if (role in ("primary", "A1 primary", "A1 secondary") and f in A.PRIMARY_FRACS) else 0.95
            c = A.welch(A.vals(data, a, f), A.vals(data, b, f), conf)
            oc = A.classify(c, a, b) if conf == 0.975 else "descriptive"
            out.append(f"| {a} − {b} | {role} | {f} | {c['diff']:+.3f} | "
                       f"{c['ci_low']:+.3f} to {c['ci_high']:+.3f} ({conf*100:.1f} %) | {oc} |")
    out.append("")
    out.append("## Primary pair at the best validation epoch (optimistic; 95 %, descriptive)\n")
    out.append("| Fraction | Δ IoU | 95 % CI |")
    out.append("|---|---|---|")
    for f in A.FRACS:
        c = A.welch(A.vals(data, "ijepa_gpuh2165", f, "test_bestval"),
                    A.vals(data, "mae_eff304k", f, "test_bestval"), 0.95)
        out.append(f"| {f} | {c['diff']:+.3f} | {c['ci_low']:+.3f} to {c['ci_high']:+.3f} |")
    out.append("")
    p = os.path.join(HERE, "paper_tables.md")
    with open(p, "w", encoding="utf-8") as fh:
        fh.write("\n".join(out))
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(out))


if __name__ == "__main__":
    main()
