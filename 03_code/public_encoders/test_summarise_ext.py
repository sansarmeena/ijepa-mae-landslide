"""Made-up numbers only. Run: python test_summarise_ext.py"""
import math, random
import summarise_ext as S
Z = [-0.02, -0.01, 0.0, 0.01, 0.02]                              # SD 0.0158
def E(g, l, w=1.0): return {"gdcld": [g + w * z for z in Z], "l70k_ood": [l + w * z for z in Z]}
R = E(0.152, 0.144); D, O = S.NEW
def go(d, o=None, nov=None, ref=R):
    x = {S.REF: ref}
    if d: x[D] = d
    if o: x[O] = o
    return S.decide(x, nov)
win, lose, same = E(0.30, 0.30), E(0.05, 0.05), E(0.15, 0.15)
n = 0
def ok(c, msg):
    global n; n += 1; assert c, msg
r = go(win, same); ok(r["outcome"] == 1 and r["winner"] == D and not r["floor_applies"], "plain win")
r = go(same, win); ok(r["outcome"] == 1 and r["winner"] == O, "EO-DINO alone wins")
r = go(win, lose); ok(r["outcome"] == 1 and r["winner"] == D, "one wins, one loses")
r = go(win, E(0.31, 0.31)); ok(r["winner"] == O, "both win, higher mean D")
r = go(win, win); ok(r["winner"] == D, "tie goes to DINOv3")
r = go(lose, lose); ok(r["outcome"] == 2, "both lose")
r = go(lose, same); ok(r["outcome"] == 3, "one loses, one unclear")
r = go(same, same); ok(r["outcome"] == 3, "unclear")
r = go(E(0.30, 0.15), E(0.15, 0.30)); ok(r["outcome"] == 3, "wins on one set only")
r = go(E(0.30, 0.05), same); ok(r["outcome"] == 3, "sets disagree")
r = go(E(0.195, 0.30), same, ref=E(0.10, 0.144)); ok(r["outcome"] == 1 and r["floor_applies"] and r["floor_sets"] == ["gdcld"], "floor, GDCLD")
r = go(E(0.30, 0.199), same, ref=E(0.152, 0.10)); ok(r["floor_applies"] and r["floor_sets"] == ["l70k_ood"], "floor, L70K")
r = go(E(0.186, 0.30), same, ref=E(0.10, 0.144)); ok(r["outcome"] == 3, "GDCLD guard 0.187 blocks")
r = go(E(0.187, 0.30), same, ref=E(0.10, 0.144)); ok(r["outcome"] == 1, "guard is inclusive")
r = go(E(0.35, 0.35, 12), same); ok(r["outcome"] == 3, "large D, interval crosses 0")
r = go(E(0.202, 0.194, .1), same, ref=E(0.152, 0.144, .1)); ok(r["outcome"] == 1, "D exactly 0.05 counts")
r = go(E(0.2019, 0.194, .1), same, ref=E(0.152, 0.144, .1)); ok(r["outcome"] == 3, "D 0.0499 does not")
r = go(E(0.102, 0.094, .1), lose, ref=E(0.152, 0.144, .1)); ok(r["outcome"] == 2, "D exactly -0.05 counts")
r = go(lose, nov={O: "does not run outside ArcGIS"}); ok(r["outcome"] == 2 and r["tested"] == [D], "EO-DINO dropped, ours wins")
r = go(win, nov={O: "x"}); ok(r["outcome"] == 1, "EO-DINO dropped, DINOv3 wins")
ok(S.decide({S.REF: R}, {D: "x", O: "x"})["outcome"] is None, "nothing tested")
r = go(E(0.15, 0.16), E(0.15, 0.15)); ok(r["stage2_encoders"] == [S.REF, D], "stage 2 encoder")
r = go(same, E(0.16, 0.16)); ok(r["stage2_encoders"] == [S.REF, O], "stage 2 encoder, EO-DINO")
for bad in ({"gdcld": [.1] * 4, "l70k_ood": [.1] * 5}, {"gdcld": [.1] * 4 + [math.nan], "l70k_ood": [.1] * 5}):
    try: go(bad, same); ok(False, "bad input accepted")
    except ValueError: n += 1
try: go(win); ok(False, "missing encoder accepted")
except ValueError: n += 1
a, b = [.2, .22, .24, .26, .28], [.17, .19, .2, .23, .24]         # at confidence 1 - p the Welch interval must touch 0
from scipy import stats
p = stats.ttest_ind(a, b, equal_var=False).pvalue
ok(abs(S.welch(a, b, 1 - p)["ci_low"]) < 1e-9, "Welch agrees with scipy")
random.seed(1)                                                   # outcomes never overlap
for _ in range(3000):
    f = lambda: {s: [min(1, max(0, random.gauss(m, .03))) for _ in range(5)] for s, m in zip(S.SETS, (random.uniform(0, .5), random.uniform(0, .5)))}
    r = S.decide({S.REF: f(), D: f(), O: f()})
    assert not (set(r["wins"]) & set(r["loses"])) and r["outcome"] in (1, 2, 3) and (r["outcome"] == 1) == bool(r["wins"])
print(n, "checks passed, plus 3000 random cases")
