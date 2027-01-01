"""Why does SD + 1e-6 move EO-DINO features by up to 1 %? Compare reduced-precision (as probe_v3 sets) and full 32-bit maths."""
import sys; sys.path.insert(0, "/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code")
import torch, checks_ext as C, ext_encoders as EX
dev = torch.device("cuda"); x = (torch.from_numpy(C.ten_patches()).permute(0, 3, 1, 2).float() / 255).to(dev)
print("setting left by probe_v3:", torch.get_float32_matmul_precision())
for name in EX.NAMES:
    e = EX.ExtEncoder(name).to(dev)
    for p in ("high", "highest"):
        torch.set_float32_matmul_precision(p)
        with torch.no_grad():
            s = e.std.clone(); f = e(x); e.std.copy_(s - 1e-6); g = e(x); e.std.copy_(s); h = e(x)
        r = [((a - b).norm(dim=1) / b.norm(dim=1)).flatten() for a, b in zip(f, g)]
        print(name, p, "max", [f"{float(t.max()):.1e}" for t in r], "median", [f"{float(t.median()):.1e}" for t in r], "repeat identical", all(torch.equal(a, b) for a, b in zip(f, h)))
print("EPS_DONE")
