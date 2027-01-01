#!/usr/bin/env python3
"""Pixel counts of the final p100 decoders (seeds given) on the transfer sets and, as a self-check, the in-region test.

Loader, decoding and counting are those of eval_transfer_v3.py / eval_perpatch_v3.py (imported, NOT changed): every
patch once, the probe's batches of 16 on 2 GPUs, eval mode, bf16 autocast. New here: the seed list, the encoder switch
and the decoder folders (trial14 for mae_eff304k seeds 0-2, external_baselines for everything new).
"""
import argparse, csv, glob, json, os, sys, time
HERE, T = os.path.dirname(os.path.abspath(__file__)), "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path[:0] = [HERE, T]
import numpy as np, torch, torch.distributed as dist
import eval_transfer_v3 as ET                    # sets EP.decode
import ext_encoders as EX
EP, PV = ET.EP, ET.EP.PV
REF = "mae_eff304k"


def decoder_path(enc, seed):
    roots = [f"{EX.W}/probe_outputs"]
    if enc == REF and seed < 3:
        roots = [f"{T}/probe_outputs_v3"]        # the registered decoders, never a copy
    hits = [p for r in roots for p in glob.glob(f"{r}/{enc}/p100_s{seed}/*/decoder_final.pt")]
    assert len(hits) == 1, (enc, seed, hits)
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True, choices=[REF, *EX.NAMES])
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--dataset", action="append", required=True, help="name=dir holding *.tar")
    ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=16)
    a = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr); dev = torch.device("cuda", lr)
    assert world == 2, "the probe used 2 GPUs; other splits change the batches"
    out = os.path.join(a.out, a.encoder)
    if rank == 0:
        os.makedirs(out, exist_ok=True)
        assert not glob.glob(f"{out}/*.npz"), f"counts already exist in {out}"
    dist.barrier()

    if a.encoder == REF:
        row = next(r for r in csv.DictReader(open(f"{T}/probe_runs_v3.tsv"), delimiter="\t") if r["encoder"] == REF)
        enc, dim = EP.build(row["ckpt"], False, 0).encoder, 1280
    else:
        enc, dim = EX.ExtEncoder(a.encoder), EX.DIM
    enc = enc.to(dev).eval()
    decs, names = [], []
    for s in a.seeds:
        p = decoder_path(a.encoder, s)
        d = PV.UPerNetDecoder(in_dim=dim, fpn_dim=512, num_classes=2)
        d.load_state_dict(torch.load(p, map_location="cpu", weights_only=True), strict=True)
        decs.append(d.to(dev).eval()); names.append({"frac": "p100", "seed": s, "decoder_final": p})
    if rank == 0:
        json.dump(names, open(f"{out}/decoders.json", "w"), indent=2)

    for spec in a.dataset:
        name, d = spec.split("=", 1)
        assert glob.glob(f"{d}/*.tar"), f"no shards in {d}"
        keys, counts, t0 = [], [], time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k, x, m, v, _ in EP.probe_loader(d, a.batch):
                x, m, v = x.to(dev, non_blocking=True), m.to(dev), v.to(dev)
                feats = enc(x)
                c = torch.empty(len(k), len(decs), 4, dtype=torch.int64, device=dev)
                for di, dec in enumerate(decs):
                    p = dec(feats, target_size=(x.shape[2], x.shape[3])).argmax(1) == 1
                    c[:, di, 0] = (p & m & v).sum((1, 2)); c[:, di, 1] = (p & ~m & v).sum((1, 2))
                    c[:, di, 2] = (~p & m & v).sum((1, 2)); c[:, di, 3] = (~p & ~m & v).sum((1, 2))
                keys += k; counts.append(c.cpu())
        np.savez_compressed(f"{out}/{name}_rank{rank}.npz", keys=np.array(keys), world=world,
                            counts=torch.cat(counts).numpy() if counts else np.zeros((0, len(decs), 4), np.int64))
        print(f"[rank {rank}] {a.encoder} {name}: {len(keys)} patches in {time.time() - t0:.0f}s", flush=True)
    dist.barrier()
    if rank == 0:
        open(f"{out}/DONE", "w").write(" ".join(x.split("=")[0] for x in a.dataset) + "\n")     # both ranks finished
        print("EVAL_EXT_DONE", a.encoder, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
