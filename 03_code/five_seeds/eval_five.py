"""eval_transfer_v3.py with five decoder seeds instead of three. The seed list is the only change to eval_perpatch_v3.py."""
import sys, types
T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"; sys.path.insert(0, T)
p = T + "/eval_perpatch_v3.py"; s = open(p, encoding="utf-8").read(); old = "else [[0, 1, 2]]"
assert s.count(old) == 1, s.count(old)
m = types.ModuleType("eval_perpatch_v3"); m.__file__ = p; sys.modules["eval_perpatch_v3"] = m
exec(compile(s.replace(old, "else [[0, 1, 2, 3, 4]]"), p, "exec"), m.__dict__)
import eval_transfer_v3 as ET
assert ET.EP is m
if __name__ == "__main__":
    m.main()
