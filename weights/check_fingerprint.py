"""Check a downloaded encoder file against the reference feature statistics in MANIFEST.json.

    python check_fingerprint.py ijepa_gpuh2165_encoder.safetensors
"""
import json, os, sys
import torch
from chronosat_encoder import load_encoder

path = sys.argv[1]
name = os.path.basename(path).split("_encoder")[0]
ref = json.load(open(os.path.join(os.path.dirname(os.path.abspath(path)), "MANIFEST.json")))["encoders"][name]
dev = "cuda" if torch.cuda.is_available() else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
enc = load_encoder(path).to(dev).eval()
x = torch.rand(2, 3, 512, 512, generator=torch.Generator().manual_seed(0)).to(dev)
with torch.no_grad():
    feats = enc(x)
ok = True
for i, (f, (m, s)) in enumerate(zip(feats, ref["fingerprint_stage_mean_std"]), 1):
    fm, fs = f.float().mean().item(), f.float().std().item()
    good = abs(fm - m) < 1e-3 * max(1, abs(m)) and abs(fs - s) < 1e-3 * max(1, abs(s))
    ok &= good
    print(f"stage {i}: mean {fm:.6f} (ref {m:.6f})  sd {fs:.6f} (ref {s:.6f})  {'OK' if good else 'DIFFERENT'}")
print("MATCH" if ok else "DOES NOT MATCH")
sys.exit(0 if ok else 1)
