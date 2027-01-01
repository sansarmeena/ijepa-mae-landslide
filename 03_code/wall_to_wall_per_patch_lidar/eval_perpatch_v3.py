#!/usr/bin/env python3
"""Per-patch pixel counts for the saved FINAL-epoch decoders of the pre-registered v3 probes.

Serves Section 6 item 7 (per-patch IoU distributions, original test shards), item 5 (wall-to-wall map,
w2w shards with a valid-pixel mask) and the re-export control (recut shards). Changes nothing in the probes:
the encoder, decoder and model classes are imported from probe_v3.py (unchanged), each encoder is built the
way probe_v3.py builds it (pl.seed_everything(seed) first, so a random encoder gets the same weights as in its
probe run), every decoder is loaded from probe_outputs_v3/<enc>/<frac>_s<seed>/*/decoder_final.pt (strict),
and the forward pass runs in eval mode under bf16 autocast as Lightning's "bf16-mixed" validation did.

One encoder pass per batch feeds all of that encoder's decoders. Every patch is evaluated once (shards split by
rank, incomplete batches kept). Output per rank and dataset: <out>/<enc>/<dataset>_rank<r>.npz with
keys, pos_frac, n_valid and counts[patch, decoder, (tp, fp, fn, tn)], plus decoders.json.

torchrun --nproc_per_node=2 eval_perpatch_v3.py --encoder ijepa_gpuh2165 --table probe_runs_v3_ijepa_gpuh2165.tsv \
    --dataset test_orig=/.../probe_data_v3/test_split/test --dataset w2w=/.../w2w/test --out /.../perpatch_v3
"""
import os, sys, io, csv, glob, json, time, argparse
import numpy as np, torch, torch.nn.functional as F
import torch.distributed as dist

T = "/mnt/projects/digeo/dgx/u0175/trial14_ijepa"
sys.path.insert(0, T)
import probe_v3 as PV                          # unchanged probe code (classes only; main() is not run)
import pytorch_lightning as pl
from PIL import Image

FRACS = ["p01", "p05", "p10", "p25", "p50", "p100"]


def read_tar(path):
    import tarfile
    cur, parts = None, {}
    with tarfile.open(path) as tf:
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.split(".", 1)
            if cur is not None and key != cur:
                yield cur, parts; parts = {}
            cur = key; parts[ext] = tf.extractfile(m).read()
    if cur is not None:
        yield cur, parts


def decode(parts):
    img = np.array(Image.open(io.BytesIO(parts["image.png"])).convert("RGB"))
    mask = np.array(Image.open(io.BytesIO(parts["mask.png"]))) > 128          # as probe_v3.decode_sample
    valid = (np.array(Image.open(io.BytesIO(parts["valid.png"]))) > 128) if "valid.png" in parts else np.ones_like(mask)
    meta = json.loads(parts["json"])
    return img, mask, valid, meta


class ShardSet(torch.utils.data.IterableDataset):
    def __init__(self, shards):
        self.shards = shards
    def __iter__(self):
        wi = torch.utils.data.get_worker_info()
        sh = self.shards if wi is None else self.shards[wi.id::wi.num_workers]
        for p in sh:
            for key, parts in read_tar(p):
                img, mask, valid, meta = decode(parts)
                yield (key, torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
                       torch.from_numpy(mask), torch.from_numpy(valid),
                       float(meta.get("pos_frac", -1.0)))


def collate(b):
    k, x, m, v, pf = zip(*b)
    return list(k), torch.stack(x), torch.stack(m), torch.stack(v), torch.tensor(pf)


def decode_wds(sample):
    img, mask, valid, meta = decode(sample)
    return (sample["__key__"], torch.from_numpy(img).permute(2, 0, 1).float() / 255.0,
            torch.from_numpy(mask), torch.from_numpy(valid), float(meta.get("pos_frac", -1.0)))


def probe_loader(shard_dir, batch_size):
    """2026-11-17: the evaluation loader of probe_v3.get_dataloader(is_train=False), same shard order, node and
    worker split (8 workers) and partial batches of 16, so every batch holds the same patches as in the probe's
    test evaluation. bf16 numerics depend on batch composition (determinism test, job 561686); with the probe's
    batches the summed counts can reproduce test_final exactly."""
    import webdataset as wds
    shards = sorted(glob.glob(os.path.join(shard_dir, "*.tar")))
    ds = (wds.WebDataset(shards, resampled=False, shardshuffle=False, nodesplitter=wds.split_by_node)
          .map(decode_wds)
          .batched(batch_size, partial=True, collation_fn=collate))
    return torch.utils.data.DataLoader(ds, batch_size=None, num_workers=8, timeout=PV.LOADER_TIMEOUT_S,
                                       pin_memory=True)


def build(ckpt, is_random, seed):
    pl.seed_everything(seed, workers=True)    # same call, same order as probe_v3.main(): random weights reproduce
    model = PV.MAELandslideProbeUPerNet(ckpt_path=ckpt, mode="frozen_decoder", lr=1e-4, weight_decay=0.01,
                                        pos_weight=3.0, fpn_dim=512, encoder_depth=48, random_encoder=is_random)
    return model


DECODER_ROOTS = ["probe_outputs_v3"]       # 2026-11-17: + probe_outputs_v3_retrain via --decoder_root (Section 10)


def load_decoder(enc, frac, seed):
    """First root that holds the decoder wins: the original probe decoder is always preferred."""
    for root in DECODER_ROOTS:
        hits = glob.glob(os.path.join(T, root, enc, f"{frac}_s{seed}", "*", "decoder_final.pt"))
        if hits:
            break
    assert len(hits) == 1, (enc, frac, seed, hits)
    dec = PV.UPerNetDecoder(in_dim=1280, fpn_dim=512, num_classes=2)
    sd = torch.load(hits[0], map_location="cpu", weights_only=False)
    dec.load_state_dict(sd, strict=True)
    return dec, hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True); ap.add_argument("--table", required=True)
    ap.add_argument("--dataset", action="append", required=True, help="name=dir holding *.tar")
    ap.add_argument("--out", required=True); ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--decoder_root", action="append", default=[],
                    help="extra decoder root under trial14_ijepa, searched after probe_outputs_v3")
    a = ap.parse_args()
    DECODER_ROOTS.extend(a.decoder_root)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    lr = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(lr); dev = torch.device("cuda", lr)

    row = next(r for r in csv.DictReader(open(a.table), delimiter="\t") if r["encoder"] == a.encoder)
    is_random = row["random"] == "1"
    groups = [[s] for s in (0, 1, 2)] if is_random else [[0, 1, 2]]   # random: one encoder per seed
    out = os.path.join(a.out, a.encoder); os.makedirs(out, exist_ok=True)

    for gi, seeds in enumerate(groups):
        model = build(row["ckpt"], is_random, seeds[0])
        enc = model.encoder.to(dev).eval()
        decs, names = [], []
        for seed in seeds:
            for frac in FRACS:
                d, path = load_decoder(a.encoder, frac, seed)
                decs.append(d.to(dev).eval()); names.append({"frac": frac, "seed": seed, "decoder_final": path})
        tag = f"_g{gi}" if is_random else ""
        if rank == 0:
            json.dump(names, open(os.path.join(out, f"decoders{tag}.json"), "w"), indent=2)
            print(f"[{a.encoder}{tag}] {len(decs)} decoders, random={is_random}", flush=True)
        for spec in a.dataset:
            name, d = spec.split("=", 1)
            dl = probe_loader(d, a.batch)
            keys, pfs, nvs, counts = [], [], [], []
            t0 = time.time()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for bi, (k, x, m, v, pf) in enumerate(dl):
                    x = x.to(dev, non_blocking=True); m = m.to(dev); v = v.to(dev)
                    feats = enc(x)
                    c = torch.empty(len(k), len(decs), 4, dtype=torch.int64, device=dev)
                    for di, dec in enumerate(decs):
                        pred = dec(feats, target_size=(x.shape[2], x.shape[3])).argmax(1) == 1
                        c[:, di, 0] = (pred & m & v).sum((1, 2)); c[:, di, 1] = (pred & ~m & v).sum((1, 2))
                        c[:, di, 2] = (~pred & m & v).sum((1, 2)); c[:, di, 3] = (~pred & ~m & v).sum((1, 2))
                    keys += k; pfs.append(pf); nvs.append(v.sum((1, 2)).cpu()); counts.append(c.cpu())
                    if rank == 0 and bi % 200 == 0:
                        print(f"  {name}{tag} rank0 batch {bi} patches {len(keys)} {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(os.path.join(out, f"{name}{tag}_rank{rank}.npz"), keys=np.array(keys),
                                pos_frac=torch.cat(pfs).numpy() if pfs else np.zeros(0),
                                n_valid=torch.cat(nvs).numpy() if nvs else np.zeros(0, np.int64),
                                counts=torch.cat(counts).numpy() if counts else np.zeros((0, len(decs), 4), np.int64))
            print(f"[rank {rank}] {name}{tag}: {len(keys)} patches in {time.time() - t0:.0f}s", flush=True)
        del model, enc, decs; torch.cuda.empty_cache()
    dist.barrier()
    if rank == 0:
        print("EVAL_PERPATCH_DONE", a.encoder, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
