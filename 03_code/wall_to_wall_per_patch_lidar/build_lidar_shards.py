#!/usr/bin/env python3
# Tile names: 32_ + easting km (3 digits) + "0" + northing km (4 digits), e.g. 32_69804894 = 698-699 km E, 4894-4895 km N.
"""Exploratory LiDAR subset (Section 6, 'Exploratory'): label shards on the wall-to-wall cells, for eval_perpatch_v3.py.

For each w2w cell (EPSG:25832, 0.2 m, 512 x 512) that overlaps the repeat-LiDAR difference tiles
(er_lidar_rerun dh/<pair>/32_EEENNNN_{dh,mask}.tif: 1 km, 0.5 m, EPSG:7791 = same UTM 32N coordinates),
a pixel takes dh and the 'ok' flag (mask bit 1: valid in both DTMs, outside planar-facet voids, valid after the
co-registration shift) from the first pair in the product's priority list that is ok there:
    LONG  = B (RER2023-24 pre-event -> APC fiumi 2024), then A (RER2022 -> APC fiumi 2024)
    EVENT = C (RER2023-24 pre-event -> CGR emergency 2023), then A2 (RER2022 -> CGR emergency 2023)
Nearest-neighbour lookup of the 0.5 m cell containing each 0.2 m pixel centre. 'Confirmed' = mapped (the cell's own
RER2023_V1 mask) and ok and |dh| > lod95_m of that km tile (95th percentile of |dh| on its stable calibration class).

Two datasets per product, same images as w2w:
  lidar_conf_<P>:   mask = confirmed;            valid = w2w valid & ok & not (mapped and not confirmed)
  lidar_unconf_<P>: mask = mapped, not confirmed; valid = w2w valid & ok & not confirmed
so the evaluation's IoU on lidar_conf is the IoU against the LiDAR-confirmed mapped pixels (unconfirmed mapped pixels
ignored, unmapped ground counted), and recall = TP / (TP + FN) on each gives the share found of confirmed and of
unconfirmed mapped pixels.
"""
import os, io, sys, json, glob, tarfile, argparse, hashlib, time
from collections import defaultdict
import numpy as np, rasterio
from PIL import Image

RES, P = 0.2, 512
PRODUCTS = {"LONG": ["B", "A"], "EVENT": ["C", "A2"]}


def tar_add(tf, name, data):
    ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0; ti.mode = 0o644
    ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
    tf.addfile(ti, io.BytesIO(data))


def png(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, format="PNG", compress_level=1); return b.getvalue()


def read_tar(path):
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


class KmTiles:
    def __init__(self, root):
        self.root, self.cache = root, {}
        self.have = {p: {os.path.basename(f)[:-7] for f in glob.glob(os.path.join(root, p, "*_dh.tif"))} for p in ("A", "A2", "B", "C")}

    def get(self, pair, e_km, n_km):
        name = f"32_{e_km:03d}0{n_km:04d}"
        if name not in self.have[pair]:
            return None
        k = (pair, name)
        if k not in self.cache:
            with rasterio.open(os.path.join(self.root, pair, name + "_dh.tif")) as s:
                dh = s.read(1); lod = float(s.tags()["lod95_m"]); b = s.bounds
                assert abs(b.left - e_km * 1000) < 1e-6 and abs(b.bottom - n_km * 1000) < 1e-6 and s.res == (0.5, 0.5)
            with rasterio.open(os.path.join(self.root, pair, name + "_mask.tif")) as s:
                mb = s.read(1); ok = (mb & 1).astype(bool); isls = (mb & 4).astype(bool)
            if len(self.cache) > 64:
                self.cache.pop(next(iter(self.cache)))
            self.cache[k] = (dh, ok, lod, isls)
        return self.cache[k]


def lidar_layers(kt, pairs, east, north):
    """dh, ok, lod per 0.2 m pixel of the cell (pixel centres), first ok pair wins."""
    xs = east + (np.arange(P) + 0.5) * RES; ys = north - (np.arange(P) + 0.5) * RES
    X, Y = np.meshgrid(xs, ys)
    dh = np.full((P, P), np.nan, np.float32); ok = np.zeros((P, P), bool); lod = np.full((P, P), np.nan, np.float32)
    src = np.full((P, P), -1, np.int8); lsl = np.zeros((P, P), bool)
    ekm = np.floor(X / 1000).astype(int); nkm = np.floor(Y / 1000).astype(int)
    for pi, pair in enumerate(pairs):
        for e, n in set(zip(ekm.ravel().tolist(), nkm.ravel().tolist())):
            t = kt.get(pair, e, n)
            if t is None:
                continue
            tdh, tok, tlod, tls = t
            sel = (ekm == e) & (nkm == n) & ~ok
            if not sel.any():
                continue
            c = np.floor((X[sel] - e * 1000) / 0.5).astype(int); r = np.floor(((n + 1) * 1000 - Y[sel]) / 0.5).astype(int)
            c = np.clip(c, 0, 1999); r = np.clip(r, 0, 1999)
            okv = tok[r, c] & np.isfinite(tdh[r, c]) & (tdh[r, c] != -9999.0)
            idx = np.flatnonzero(sel)[okv]
            dh.flat[idx] = tdh[r[okv], c[okv]]; ok.flat[idx] = True; lod.flat[idx] = tlod; src.flat[idx] = pi
            lsl.flat[idx] = tls[r[okv], c[okv]]
    return dh, ok, lod, src, lsl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w2w", required=True); ap.add_argument("--lidar", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--shard_slice", default="", help="test only, e.g. 200:210")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "manifest_lidar.json")):
        raise SystemExit("output exists")
    kt = KmTiles(a.lidar)
    print({p: len(v) for p, v in kt.have.items()}, "km tiles", flush=True)
    writers, stats = {}, defaultdict(lambda: defaultdict(int))
    for prod in PRODUCTS:
        for kind in ("conf", "unconf"):
            d = os.path.join(a.out, f"lidar_{kind}_{prod}"); os.makedirs(d, exist_ok=True)
    t0 = time.time()
    shards = sorted(glob.glob(os.path.join(a.w2w, "*.tar")))
    if a.shard_slice:
        i, j = map(int, a.shard_slice.split(":")); shards = shards[i:j]
    for si, sp in enumerate(shards):
        outs = {}
        for key, parts in read_tar(sp):
            meta = json.loads(parts["json"])
            e0, n0 = meta["east"], meta["north"]
            # quick reject: no km tile of any pair under the cell corners
            corners = {(int(np.floor(x / 1000)), int(np.floor(y / 1000))) for x in (e0, e0 + P * RES - 1e-6) for y in (n0, n0 - P * RES + 1e-6)}
            if not any(f"32_{e:03d}0{n:04d}" in kt.have[p] for p in ("A", "A2", "B", "C") for e, n in corners):
                continue
            valid = np.array(Image.open(io.BytesIO(parts["valid.png"]))) > 128
            mapped = np.array(Image.open(io.BytesIO(parts["mask.png"]))) > 128
            for prod, pairs in PRODUCTS.items():
                dh, ok, lod, src, lsl = lidar_layers(kt, pairs, e0, n0)
                cov = valid & ok
                if not cov.any():
                    continue
                conf = mapped & cov & (np.abs(dh) > lod)
                unconf = mapped & cov & ~conf
                st = stats[prod]
                st["cells"] += 1; st["covered_px"] += int(cov.sum()); st["mapped_px"] += int((mapped & cov).sum())
                st["confirmed_px"] += int(conf.sum())
                # alignment check: our RER2023_V1 mask vs the LiDAR tiles' own landslide bit (same inventory, 0.5 m)
                st["align_both"] += int((mapped & lsl & cov).sum()); st["align_ours_only"] += int((mapped & ~lsl & cov).sum())
                st["align_lidar_only"] += int((~mapped & lsl & cov).sum())
                for i, pr in enumerate(pairs):
                    st[f"covered_px_{pr}"] += int((cov & (src == i)).sum())
                for kind, m, v in (("conf", conf, cov & ~unconf), ("unconf", unconf, cov & ~conf)):
                    name = f"lidar_{kind}_{prod}"
                    if name not in outs:
                        path = os.path.join(a.out, name, os.path.basename(sp))
                        outs[name] = (tarfile.open(path + ".part", "w", format=tarfile.USTAR_FORMAT), path)
                    tf = outs[name][0]
                    mm = dict(meta, lidar_product=prod, lidar_pairs=pairs, n_covered=int(cov.sum()), n_conf=int(conf.sum()),
                              n_unconf=int(unconf.sum()), pos_frac=float(m[v].mean()) if v.any() else 0.0)
                    tar_add(tf, key + ".image.png", parts["image.png"])
                    tar_add(tf, key + ".json", json.dumps(mm, sort_keys=True).encode())
                    tar_add(tf, key + ".mask.png", png(m.astype(np.uint8) * 255))
                    tar_add(tf, key + ".valid.png", png(v.astype(np.uint8) * 255))
        for name, (tf, path) in outs.items():
            tf.close(); os.replace(path + ".part", path)
        if si % 50 == 0:
            print(f"  shard {si}/{len(shards)}  {dict((k, dict(v)) for k, v in stats.items())}  {time.time() - t0:.0f}s", flush=True)
    md5 = {}
    for d in sorted(glob.glob(os.path.join(a.out, "lidar_*"))):
        for f in sorted(glob.glob(os.path.join(d, "*.tar"))):
            h = hashlib.md5(open(f, "rb").read()).hexdigest(); md5[os.path.relpath(f, a.out)] = h
    man = {"products": PRODUCTS, "stats": {k: dict(v) for k, v in stats.items()}, "shard_md5": md5,
           "km_tiles": {p: len(v) for p, v in kt.have.items()}, "seconds": round(time.time() - t0)}
    json.dump(man, open(os.path.join(a.out, "manifest_lidar.json"), "w"), indent=2)
    with open(os.path.join(a.out, "SHARDS_lidar.md5"), "w") as f:
        for k, h in sorted(md5.items()):
            f.write(f"{h}  {k}\n")
    print(json.dumps({k: v for k, v in man.items() if k != "shard_md5"}, indent=2)); print("DONE")


if __name__ == "__main__":
    main()
