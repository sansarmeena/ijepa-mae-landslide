"""Export the encoder-only weights of the two primary encoders for the Zenodo deposit.

For each checkpoint: verify its recorded checksum, extract the encoder tensors with exactly the key
mapping of probe_v3.py (student.* / encoder.*, Mamba keys dropped, patch/pos renamed), load them into
ChronoSatEncoder with strict=True, save them (safetensors if available, else .pt), reload the saved file
and require bit-identical tensors and features, and record a feature fingerprint and sha256 in a manifest.
"""
import hashlib, json, os, sys, time
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chronosat_encoder import ChronoSatEncoder, N_PARAMS, load_encoder  # noqa: E402

R = "/mnt/projects/digeo/dgx/u0175"
OUT = os.path.join(HERE, "out")
os.makedirs(OUT, exist_ok=True)
JOBS = [
    # (deposit name, checkpoint, hash algorithm, recorded hash or prefix)
    ("ijepa_gpuh2165", f"{R}/trial14_ijepa/probe_ckpts/ijepa_gpuh2165.ckpt", "md5",
     "a120698e9d926b72e40cce4558fd5d9f"),
    ("mae_eff304k", f"{R}/ARCHIVE_MAEJEPA_PAPER_2026-09-30/02_checkpoints/"
     "MAE_eff304k__TABLE4_multiseed_and_controls__sha256_f091988d.ckpt", "sha256", "f091988d"),
]

try:
    from safetensors.torch import save_file
    EXT = ".safetensors"
except ImportError:
    save_file = None
    EXT = ".pt"


def file_hash(path, algo):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def probe_mapping(state_dict):
    """Copied from probe_v3.py (MD5 d5b37a70...), encoder part only."""
    enc, dropped = {}, 0
    for k, v in state_dict.items():
        if k.startswith("encoder.") or k.startswith("student."):
            sub_k = k.replace("encoder.", "").replace("student.", "")
            if ".temporal." in sub_k:
                dropped += 1
                continue
            if sub_k == "patch.weight":
                sub_k = "patch_embed.weight"
            elif sub_k == "patch.bias":
                sub_k = "patch_embed.bias"
            elif sub_k == "pos":
                sub_k = "pos_embed"
            enc[sub_k] = v
    return enc, dropped


@torch.no_grad()
def fingerprint(enc, dev):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    g = torch.Generator().manual_seed(0)
    x = torch.rand(2, 3, 512, 512, generator=g).to(dev)
    feats = enc.to(dev).eval()(x)
    return [f.detach().float().cpu() for f in feats]


dev = "cuda" if torch.cuda.is_available() else "cpu"
manifest = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), "torch": torch.__version__, "device": dev,
            "format": EXT, "encoders": {}}
for name, ckpt_path, algo, want in JOBS:
    print(f"[{name}] hashing {ckpt_path}", flush=True)
    got = file_hash(ckpt_path, algo)
    assert got.startswith(want), f"{name}: {algo} {got} does not match recorded {want}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ckpt["state_dict"] if "state_dict" in ckpt else ckpt
    enc_sd, dropped = probe_mapping(sd)
    del ckpt, sd
    enc = ChronoSatEncoder()
    enc.load_state_dict(enc_sd, strict=True)                     # no missing or unexpected key
    n = sum(p.numel() for p in enc.parameters())
    assert n == N_PARAMS, (name, n)
    clean = {k: v.detach().float().contiguous().clone() for k, v in enc.state_dict().items()}
    out_path = os.path.join(OUT, f"{name}_encoder{EXT}")
    if save_file:
        save_file(clean, out_path, metadata={"name": name, "source_checkpoint": os.path.basename(ckpt_path),
                                             f"source_{algo}": got, "params": str(n)})
    else:
        torch.save(clean, out_path)
    # reload the written file and require identical tensors and identical features
    enc2 = load_encoder(out_path)
    sd2 = enc2.state_dict()
    assert sd2.keys() == clean.keys() and all(torch.equal(sd2[k], clean[k]) for k in clean), name
    f1 = fingerprint(enc, dev)
    f2 = fingerprint(enc2, dev)
    assert all(torch.equal(a, b) for a, b in zip(f1, f2)), name
    manifest["encoders"][name] = {
        "file": os.path.basename(out_path), "bytes": os.path.getsize(out_path),
        "sha256": file_hash(out_path, "sha256"), "tensors": len(clean), "params": n,
        "source_checkpoint": ckpt_path, f"source_{algo}": got, "dropped_unused_temporal_keys": dropped,
        "fingerprint_input": "torch.rand(2,3,512,512, generator=torch.Generator().manual_seed(0)), fp32, no TF32",
        "fingerprint_stage_mean_std": [[round(f.mean().item(), 6), round(f.std().item(), 6)] for f in f1],
    }
    print(json.dumps(manifest["encoders"][name], indent=1), flush=True)
    del enc, enc2, clean, enc_sd
    torch.cuda.empty_cache() if dev == "cuda" else None

with open(os.path.join(OUT, "MANIFEST.json"), "w") as f:
    json.dump(manifest, f, indent=1)
with open(os.path.join(OUT, "SHA256SUMS"), "w") as f:
    for v in manifest["encoders"].values():
        f.write(f"{v['sha256']}  {v['file']}\n")
print("EXPORT OK", flush=True)
