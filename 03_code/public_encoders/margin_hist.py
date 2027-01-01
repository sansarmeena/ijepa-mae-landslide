#!/usr/bin/env python3
"""Histograms of (landslide logit - background logit) for the final p100 decoders. Encoder, decoder, loader and batches
as in eval_transfer_ext.py (imported, unchanged). Bin i holds edges[i-1] < margin <= edges[i]; 0 is an edge, so
'margin > 0' is exactly the argmax decision of the scorer."""
import argparse, csv, glob, os, sys, time
W = "/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines"
sys.path.insert(0, W + "/code")
import numpy as np, torch, torch.distributed as dist
import eval_transfer_ext as X
EP, PV, EX, T = X.EP, X.PV, X.EX, X.T
EDGES = np.round(np.arange(-400, 401) * 0.05, 2).astype(np.float32); NB = len(EDGES) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True); ap.add_argument("--dataset", action="append", required=True)
    ap.add_argument("--per_patch", nargs="*", default=[]); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dist.init_process_group("nccl"); rank, world = dist.get_rank(), dist.get_world_size(); assert world == 2
    lr = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr); dev = torch.device("cuda", lr)
    out = f"{a.out}/{a.encoder}"; os.makedirs(out, exist_ok=True)
    assert not glob.glob(f"{out}/*_rank{rank}.npz"), "output exists"
    if a.encoder == X.REF:
        row = next(r for r in csv.DictReader(open(f"{T}/probe_runs_v3.tsv"), delimiter="\t") if r["encoder"] == X.REF)
        enc, dim = EP.build(row["ckpt"], False, 0).encoder, 1280
    else:
        enc, dim = EX.ExtEncoder(a.encoder), EX.DIM
    enc = enc.to(dev).eval(); decs = []
    for s in range(5):
        d = PV.UPerNetDecoder(in_dim=dim, fpn_dim=512, num_classes=2)
        d.load_state_dict(torch.load(X.decoder_path(a.encoder, s), map_location="cpu", weights_only=True), strict=True)
        decs.append(d.to(dev).eval())
    edges = torch.tensor(EDGES, device=dev)
    for spec in a.dataset:
        name, d = spec.split("=", 1); keys, H, t0 = [], [], time.time()
        assert glob.glob(f"{d}/*.tar"), d
        tot = torch.zeros(5, 2, NB, dtype=torch.int64, device=dev)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k, x, m, v, _ in EP.probe_loader(d, 16):
                x, m, v = x.to(dev, non_blocking=True), m.to(dev), v.to(dev); feats = enc(x); n = len(k)
                base = (torch.arange(n, device=dev).view(-1, 1, 1) * 2 + m.long()) * NB
                h = torch.empty(n, 5, 2, NB, dtype=torch.int64, device=dev)
                for di, dec in enumerate(decs):
                    lo = dec(feats, target_size=(x.shape[2], x.shape[3]))
                    mg = lo[:, 1].float() - lo[:, 0].float()
                    assert torch.isfinite(mg).all()
                    h[:, di] = torch.bincount((base + torch.bucketize(mg.contiguous(), edges))[v], minlength=n * 2 * NB).view(n, 2, NB)
                keys += k; tot += h.sum(0)
                if name in a.per_patch: H.append(h.int().cpu())
        np.savez_compressed(f"{out}/{name}_rank{rank}.npz", keys=np.array(keys), edges=EDGES, total=tot.cpu().numpy(),
                            **({"hist": torch.cat(H).numpy()} if H else {}))
        print(f"[rank {rank}] {a.encoder} {name}: {len(keys)} patches in {time.time() - t0:.0f}s", flush=True)
    dist.barrier()
    if rank == 0: open(f"{out}/DONE", "w").write("ok\n"); print("HIST_DONE", a.encoder, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
