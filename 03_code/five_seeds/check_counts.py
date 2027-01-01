"""Seeds 0-2 must repeat the registered transfer counts exactly. Prints IoU per seed (Landslide70K here: original masks)."""
import numpy as np
R = "/mnt/projects/digeo/dgx/u0175/"; E = "ijepa_gpuh2165"
def load(d, s):
    z = [np.load(f"{d}/{E}/{s}_rank{r}.npz") for r in (0, 1)]
    k = np.concatenate([a["keys"] for a in z]); c = np.concatenate([a["counts"] for a in z]); o = np.argsort(k)
    assert len(set(k)) == len(k); return k[o], c[o]
for s, n in (("gdcld", 17729), ("l70k", 2322), ("inregion", None)):
    k, c = load(R + "claude_ops/ijepa_seeds34/transfer", s); assert c.shape[1] == 5 and n in (None, len(k)), (s, c.shape)
    if n:
        k0, c0 = load(R + "trial14_ijepa/transfer_v3", s); assert (k == k0).all()
        d = np.abs(c[:, :3] - c0).sum(); print(s, "pixels different from the registered counts, seeds 0-2:", int(d)); assert d == 0
    t = c.sum(0).astype(float); print(s, len(k), "IoU seeds 0-4:", np.round(t[:, 0] / t[:, :3].sum(1), 4), "tp fp fn tn:", t.astype(int).tolist())
print("COUNTS_OK")
