#!/usr/bin/env python3
"""Synthetic test of analyse_v3.py: t quantiles, the four decision outcomes, completeness check."""
import importlib.util, json, os, sys, tempfile, subprocess

here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("an", os.path.join(here, "analyse_v3.py"))
an = importlib.util.module_from_spec(spec); spec.loader.exec_module(an)
ok = []
for q, df, ref in [(0.975, 4, 2.7764), (0.9875, 4, 3.4954), (0.9875, 2, 6.2053), (0.975, 30, 2.0423), (0.975, 3, 3.1824)]:
    v = an.t_ppf(q, df)
    ok.append(abs(v - ref) < 2e-3); print(f"t_ppf({q}, {df}) = {v:.4f}  (ref {ref})  {'PASS' if ok[-1] else 'FAIL'}")
v = an.t_ppf(0.975, 3.3)                                    # non-integer Welch df: must lie between df 3 and 4
ok.append(2.7764 < v < 3.1824); print(f"t_ppf(0.975, 3.3) = {v:.4f} between df 4 and df 3  {'PASS' if ok[-1] else 'FAIL'}")

def case(a, b):
    c = an.welch(a, b, 0.975); return an.classify(c, "A", "B")
cases = [([0.46, 0.462, 0.458], [0.40, 0.401, 0.399], "A better"),
         ([0.40, 0.401, 0.399], [0.46, 0.462, 0.458], "B better"),
         ([0.450, 0.452, 0.451], [0.449, 0.451, 0.450], "practically equivalent"),
         ([0.47, 0.42, 0.45], [0.44, 0.43, 0.46], "inconclusive"),
         ([0.415, 0.416, 0.414], [0.40, 0.401, 0.399], "practically equivalent"),  # real but < delta, CI inside +-0.02
         ([0.43, 0.425, 0.435], [0.415, 0.41, 0.42], "inconclusive")]              # mean +0.015 < delta, CI reaches past +0.02
for a, b, want in cases:
    got = case(a, b); ok.append(got == want); print(f"{want:24s} -> {got:24s} {'PASS' if got == want else 'FAIL'}")

tmp = tempfile.mkdtemp()
for enc, base in [("ijepa_gpuh2165", 0.43), ("mae_eff304k", 0.45), ("random", 0.30)]:
    os.makedirs(os.path.join(tmp, enc))
    for i, frac in enumerate(an.FRACS):
        for s in range(3 if enc != "random" or frac != "p50" else 2):          # one missing seed on purpose
            r = {"test_final": {"iou": base + 0.01 * i + 0.002 * s, "pixels": 123},
                 "test_bestval": {"iou": base + 0.01 * i + 0.003 * s + 0.01, "pixels": 123}}
            json.dump(r, open(os.path.join(tmp, enc, f"{frac}_s{s}.json"), "w"))
out = subprocess.run([sys.executable, "-I", os.path.join(here, "analyse_v3.py"), tmp, os.path.join(tmp, "rep")],
                     capture_output=True, text=True, encoding="utf-8")
rep = out.stdout
if out.returncode:
    print(out.stderr[-800:])
ok.append("random p50: 2 of 3 seeds" in rep); print("completeness flag", "PASS" if ok[-1] else "FAIL")
ok.append("(identical in every run)" in rep); print("pixel check", "PASS" if ok[-1] else "FAIL")
ok.append("mae_eff304k better" in rep); print("primary outcome on synthetic data", "PASS" if ok[-1] else "FAIL")
print("ALL PASS" if all(ok) else "SOME CHECKS FAILED")
