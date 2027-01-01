#!/usr/bin/env python3
"""Label-fraction folders for benchmark v3 (pre-registration Section 3), as symlinks.
Same rule as the preprint's make_rer_label_efficiency_subsets.py: the first
ceil(N x fraction) training shards in MD5-of-name order; validation and test complete.

python3 make_probe_fractions_v3.py /mnt/.../landslide_shards_v3 /mnt/.../trial14_ijepa/probe_data_v3
"""
import hashlib, json, math, os, sys
from pathlib import Path

src, out = Path(sys.argv[1]), Path(sys.argv[2])
if out.exists():
    raise SystemExit(f"{out} exists; refusing to overwrite")
fractions = {"p01": 0.01, "p05": 0.05, "p10": 0.10, "p25": 0.25, "p50": 0.50, "p100": 1.00}
train = sorted((src / "train").glob("*.tar"), key=lambda p: hashlib.md5(p.name.encode()).hexdigest())
val = sorted((src / "val").glob("*.tar"))
test = sorted((src / "test").glob("*.tar"))
assert train and val and test, "v3 build incomplete"
record = {"source": str(src), "train_shards": len(train), "val_shards": len(val), "test_shards": len(test), "fractions": {}}
for tag, frac in fractions.items():
    n = len(train) if frac == 1.0 else max(1, math.ceil(len(train) * frac))
    for split, files in (("train", train[:n]), ("val", val)):
        d = out / tag / split
        d.mkdir(parents=True)
        for f in files:
            os.symlink(f, d / f.name)
    record["fractions"][tag] = {"train_shards": n, "first_shard": train[0].name, "last_shard": train[n - 1].name}
    print(tag, n, "train shards")
d = out / "test_split" / "test"
d.mkdir(parents=True)
for f in test:
    os.symlink(f, d / f.name)
(out / "fractions.json").write_text(json.dumps(record, indent=2))
print("test", len(test), "shards ->", d)
