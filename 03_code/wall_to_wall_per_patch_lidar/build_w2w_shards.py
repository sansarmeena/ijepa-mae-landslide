#!/usr/bin/env python3
"""Section 6 item 5 (wall-to-wall test map) and the re-export control, from the RER ImageServer tiles.

Inputs: tiles/<tile_id>.tif from fetch_test_tiles.py (public/Cgr_emg_202305_RGB at the exact v3 test-tile
footprints), test_pairs_index.tsv (every v3 test pair: shard, key, tile, x, y), RER2023_V1_epsg25832.shp.

Masks are rasterised per tile exactly as build_landslide_dataset_no_empty_shards.py did (rasterio.features.rasterize,
polygons intersecting the tile bounds, fill 0, all_touched False), and PNGs are encoded with the same cv2 calls.

Outputs (webdataset tars, fixed tar metadata):
  recut/test/ls_test_NNNNN.tar  the 71,621 v3 test pairs, same keys, same shard grouping and order, cut from the
                                 re-exported tiles (control for the small radiometric difference to the lost originals)
  w2w/test/w2w_rRRRR.tar        non-overlapping 512 px cells on one 0.2 m grid anchored at the test area's top-left,
                                 every cell that touches a test tile; no dark filter, no negative subsampling.
                                 valid.png = pixel inside a test tile and not R=G=B=0 (only valid pixels are scored).
  manifest_w2w.json, SHARDS_w2w.md5
"""
import sys, os, io, csv, json, tarfile, hashlib, math, time, argparse
from collections import defaultdict, OrderedDict
from multiprocessing import Pool
import numpy as np, rasterio, geopandas as gpd, shapely
try:
    import cv2                                  # as the v2 builder
except ImportError:                             # lossless PNG either way: decoded pixels are identical
    cv2 = None
from PIL import Image
from rasterio.features import rasterize

RES, N, P = 0.2, 3000, 512
_G = {}


def tar_add(tf, name, data):
    ti = tarfile.TarInfo(name); ti.size = len(data); ti.mtime = 0; ti.mode = 0o644
    ti.uid = ti.gid = 0; ti.uname = ti.gname = ""
    tf.addfile(ti, io.BytesIO(data))


def _pil_png(a):
    bio = io.BytesIO(); Image.fromarray(a).save(bio, format="PNG", compress_level=1); return bio.getvalue()


def png_rgb(img):
    if cv2 is None:
        return _pil_png(img)
    ok, b = cv2.imencode(".png", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_PNG_COMPRESSION, 1]); assert ok
    return b.tobytes()


def png_mask(m):
    if cv2 is None:
        return _pil_png((m * 255).astype(np.uint8))
    ok, b = cv2.imencode(".png", (m * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1]); assert ok
    return b.tobytes()


def init(tiles_dir, shp):
    _G["tiles"] = tiles_dir
    try:
        _G["gdf"] = gpd.read_file(shp, engine="pyogrio")
    except Exception:
        _G["gdf"] = gpd.read_file(shp)
    _G["sidx"] = _G["gdf"].sindex
    _G["cache"] = OrderedDict()


def load_tile(tid):
    c = _G["cache"]
    if tid in c:
        c.move_to_end(tid); return c[tid]
    with rasterio.open(os.path.join(_G["tiles"], tid + ".tif")) as src:
        img = src.read([1, 2, 3]).transpose(1, 2, 0); tr = src.transform; b = src.bounds
    idx = _G["sidx"].query(shapely.geometry.box(b.left, b.bottom, b.right, b.top), predicate="intersects")
    polys = list(_G["gdf"].geometry.iloc[idx])
    m = (rasterize([(p, 1) for p in polys], out_shape=(N, N), transform=tr, fill=0, dtype=np.uint8)
         if polys else np.zeros((N, N), np.uint8))
    c[tid] = (img, m)
    if len(c) > 24:
        c.popitem(last=False)
    return c[tid]


def do_recut(job):
    shard, rows, out = job
    path = os.path.join(out, shard); tmp = path + ".part"
    n = 0
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tf:
        for r in rows:
            img, m = load_tile(r["tile_id"]); x, y = int(r["x"]), int(r["y"])
            meta = {"tile_id": r["tile_id"], "x": x, "y": y, "east": float(r["east"]), "north": float(r["north"]),
                    "crs": "EPSG:25832", "split": "test", "source": "RER ImageServer public/Cgr_emg_202305_RGB re-export",
                    "pos_frac": float(m[y:y + P, x:x + P].mean())}
            k = r["key"]
            tar_add(tf, k + ".image.png", png_rgb(np.ascontiguousarray(img[y:y + P, x:x + P])))
            tar_add(tf, k + ".json", json.dumps(meta, sort_keys=True).encode())
            tar_add(tf, k + ".mask.png", png_mask(m[y:y + P, x:x + P]))
            n += 1
    os.replace(tmp, path)
    return shard, n


def do_w2w_row(job):
    i, cells, tiles_by_cell, grid, out = job
    L0, T0, origin = grid["L0"], grid["T0"], grid["origin"]
    path = os.path.join(out, f"w2w_r{i:04d}.tar"); tmp = path + ".part"
    stats = []
    with tarfile.open(tmp, "w", format=tarfile.USTAR_FORMAT) as tf:
        for j in cells:
            img = np.zeros((P, P, 3), np.uint8); m = np.zeros((P, P), np.uint8); inside = np.zeros((P, P), bool)
            cx0, cy0 = j * P, i * P
            for tid in tiles_by_cell[(i, j)]:
                ox, oy = origin[tid]
                x0, x1 = max(cx0, ox), min(cx0 + P, ox + N); y0, y1 = max(cy0, oy), min(cy0 + P, oy + N)
                if x0 >= x1 or y0 >= y1:
                    continue
                timg, tm = load_tile(tid)
                img[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = timg[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
                m[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = tm[y0 - oy:y1 - oy, x0 - ox:x1 - ox]
                inside[y0 - cy0:y1 - cy0, x0 - cx0:x1 - cx0] = True
            valid = inside & ~(img == 0).all(-1)
            nv = int(valid.sum())
            if nv == 0:
                continue
            key = f"w2w_r{i:04d}_c{j:04d}"
            meta = {"cell_row": i, "cell_col": j, "east": L0 + cx0 * RES, "north": T0 - cy0 * RES, "crs": "EPSG:25832",
                    "split": "test_w2w", "source": "RER ImageServer public/Cgr_emg_202305_RGB re-export",
                    "n_inside": int(inside.sum()), "n_valid": nv, "n_pos_valid": int((m.astype(bool) & valid).sum()),
                    "tiles": tiles_by_cell[(i, j)]}
            tar_add(tf, key + ".image.png", png_rgb(img))
            tar_add(tf, key + ".json", json.dumps(meta, sort_keys=True).encode())
            tar_add(tf, key + ".mask.png", png_mask(m))
            tar_add(tf, key + ".valid.png", png_mask(valid.astype(np.uint8)))
            stats.append((nv, meta["n_pos_valid"], int(inside.sum())))
    os.replace(tmp, path)
    return i, len(stats), sum(s[0] for s in stats), sum(s[1] for s in stats), sum(s[2] for s in stats)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", required=True); ap.add_argument("--index", required=True)
    ap.add_argument("--shp", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--only", choices=["recut", "w2w", "both"], default="both")
    a = ap.parse_args()
    t0 = time.time()
    rows = list(csv.DictReader(open(a.index), delimiter="\t"))
    left, top = {}, {}
    for r in rows:
        left[r["tile_id"]] = float(r["east"]) - int(r["x"]) * RES; top[r["tile_id"]] = float(r["north"]) + int(r["y"]) * RES
    tids = sorted(left)
    missing = [t for t in tids if not os.path.exists(os.path.join(a.tiles, t + ".tif.md5"))]
    if missing:
        raise SystemExit(f"{len(missing)} tiles not downloaded yet, e.g. {missing[:3]}")
    L0, T0 = min(left.values()), max(top.values())
    origin, worst = {}, 0.0
    for t in tids:
        fx, fy = (left[t] - L0) / RES, (T0 - top[t]) / RES
        origin[t] = (round(fx), round(fy)); worst = max(worst, abs(fx - round(fx)), abs(fy - round(fy)))
    assert worst < 0.1, f"tile origins are off the common 0.2 m grid by {worst} px"
    grid = {"L0": L0, "T0": T0, "origin": origin}
    print(f"{len(tids)} test tiles, {len(rows)} test pairs; worst sub-pixel offset {worst:.4f} px", flush=True)

    manifest = {"source": "RER ImageServer public/Cgr_emg_202305_RGB, exportImage EPSG:25832 0.2 m nearest",
                "test_tiles": len(tids), "grid_origin": [L0, T0], "worst_subpixel_offset_px": worst}

    if a.only in ("recut", "both"):
        out = os.path.join(a.out, "recut", "test"); os.makedirs(out, exist_ok=True)
        by_shard = OrderedDict()
        for r in rows:
            by_shard.setdefault(r["shard"], []).append(r)
        jobs = [(s, rs, out) for s, rs in by_shard.items()]
        done = 0
        with Pool(a.workers, initializer=init, initargs=(a.tiles, a.shp)) as pool:
            for s, n in pool.imap_unordered(do_recut, jobs):
                done += n
                print(f"  recut {s} {n}  total {done}  {time.time() - t0:.0f}s", flush=True)
        assert done == len(rows)
        manifest["recut_pairs"] = done

    if a.only in ("w2w", "both"):
        out = os.path.join(a.out, "w2w", "test"); os.makedirs(out, exist_ok=True)
        tiles_by_cell = defaultdict(list)
        for t in tids:
            ox, oy = origin[t]
            for i in range(oy // P, (oy + N - 1) // P + 1):
                for j in range(ox // P, (ox + N - 1) // P + 1):
                    tiles_by_cell[(i, j)].append(t)
        rows_c = defaultdict(list)
        for (i, j) in sorted(tiles_by_cell):
            rows_c[i].append(j)
        jobs = [(i, js, {(i, j): tiles_by_cell[(i, j)] for j in js}, grid, out) for i, js in sorted(rows_c.items())]
        tot = defaultdict(int)
        with Pool(a.workers, initializer=init, initargs=(a.tiles, a.shp)) as pool:
            for i, nc, nv, npos, nin in pool.imap_unordered(do_w2w_row, jobs):
                tot["cells"] += nc; tot["valid_px"] += nv; tot["pos_valid_px"] += npos; tot["inside_px"] += nin
                print(f"  w2w row {i} cells {nc}  total {tot['cells']}  {time.time() - t0:.0f}s", flush=True)
        manifest["w2w"] = dict(tot, candidate_cells=len(tiles_by_cell), cell_rows=len(rows_c),
                               expected_inside_px=len(tids) * N * N)
        assert tot["inside_px"] == len(tids) * N * N, "test-tile pixels not covered exactly once"

    shards = sorted(os.path.relpath(os.path.join(d, f), a.out) for d, _, fs in os.walk(a.out) for f in fs if f.endswith(".tar"))
    manifest["shard_md5"] = {s: md5(os.path.join(a.out, s)) for s in shards}
    manifest["seconds"] = round(time.time() - t0)
    json.dump(manifest, open(os.path.join(a.out, "manifest_w2w.json"), "w"), indent=2)
    with open(os.path.join(a.out, "SHARDS_w2w.md5"), "w") as f:
        for s, h in sorted(manifest["shard_md5"].items()):
            f.write(f"{h}  {s}\n")
    print(json.dumps({k: v for k, v in manifest.items() if k != "shard_md5"}, indent=2))
    print("DONE", manifest["seconds"], "s")


if __name__ == "__main__":
    main()
