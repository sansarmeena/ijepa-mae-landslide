#!/usr/bin/env python3
"""Benchmark v3 for the pre-registered MAE vs I-JEPA comparison
(PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md, Section 3).

Built from the regenerated v2 shards (landslide_shards/, 10 June 2026), because the
2023 CGR source tiles are no longer on the DGX (logged as a deviation). Every pair is
copied byte for byte. Only the json gains the v3 split and block.

Phase 1 (index): read every sample's json, recover the tile split and tile centres,
apply the frozen test-area rule (6 km blocks in MD5 order until >= 15 % of polygon
tiles) and the 1,200 m buffer.
Phase 2 (write): write train / val / test shards of 500 pairs in fixed source order with
fixed tar metadata (byte-reproducible), plus a manifest with counts and shard MD5s.
Asserts that train + val + test + buffer = all v2 pairs.

python3 build_benchmark_v3.py --src /mnt/.../landslide_shards --out /mnt/.../landslide_shards_v3
"""
import argparse, hashlib, io, json, math, os, tarfile, time
from collections import defaultdict

TILE_M, BLOCK_M, BUFFER_M = 600.0, 6000.0, 1200.0
TEST_FRAC_POS_TILES = 0.15
PAIRS_PER_SHARD = 500
RES = 0.2


def iter_samples(path):
    """Yield (key, {ext: bytes}) per webdataset sample, in tar order."""
    with tarfile.open(path, "r") as tf:
        cur, parts = None, {}
        for m in tf:
            if not m.isfile():
                continue
            key, ext = m.name.split(".", 1)
            if key != cur and cur is not None:
                yield cur, parts
                parts = {}
            cur = key
            parts[ext] = tf.extractfile(m).read()
        if cur is not None:
            yield cur, parts


def iter_json(path):
    with tarfile.open(path, "r") as tf:
        for m in tf:
            if m.isfile() and m.name.endswith(".json"):
                yield m.name[:-5], json.load(tf.extractfile(m))


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


class ShardWriter:
    def __init__(self, out_dir, split):
        self.dir = os.path.join(out_dir, split)
        os.makedirs(self.dir, exist_ok=True)
        self.split, self.idx, self.n, self.tf, self.paths, self.count = split, 0, 0, None, [], 0

    def write(self, key, parts):
        if self.tf is None:
            p = os.path.join(self.dir, f"ls_{self.split}_{self.idx:05d}.tar")
            self.paths.append(p)
            self.tf = tarfile.open(p, "w", format=tarfile.USTAR_FORMAT)
        for ext in sorted(parts):                         # fixed member order and metadata
            data = parts[ext]
            ti = tarfile.TarInfo(f"{key}.{ext}")
            ti.size, ti.mtime, ti.mode, ti.uid, ti.gid = len(data), 0, 0o644, 0, 0
            ti.uname = ti.gname = ""
            self.tf.addfile(ti, io.BytesIO(data))
        self.n += 1; self.count += 1
        if self.n >= PAIRS_PER_SHARD:
            self.close(); self.idx += 1; self.n = 0

    def close(self):
        if self.tf is not None:
            self.tf.close(); self.tf = None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit_shards", type=int, default=0, help="test mode: first N shards per split only")
    ap.add_argument("--index_only", action="store_true")
    a = ap.parse_args()
    if os.path.exists(os.path.join(a.out, "manifest.json")):
        raise SystemExit(f"{a.out} already holds a v3 build; refusing to overwrite")
    os.makedirs(a.out, exist_ok=True)

    src = {s: sorted(os.path.join(a.src, s, f) for f in os.listdir(os.path.join(a.src, s)) if f.endswith(".tar"))
           for s in ("train", "val")}
    if a.limit_shards:
        src = {s: v[:a.limit_shards] for s, v in src.items()}
    print({s: len(v) for s, v in src.items()}, "source shards", flush=True)

    # ---------------- phase 1: index
    t0 = time.time()
    tiles = {}                        # tile_id -> dict(split, left, top, pos, n_pairs)
    n_pairs = {"train": 0, "val": 0}
    for split, paths in src.items():
        for i, p in enumerate(paths):
            for key, d in iter_json(p):
                tid = d["tile_id"]
                left = d["east"] - d["x"] * RES
                top = d["north"] + d["y"] * RES
                t = tiles.setdefault(tid, {"split": split, "left": left, "top": top, "pos": False, "n_pairs": 0})
                assert t["split"] == split, f"tile {tid} in two splits"
                assert abs(t["left"] - left) < 0.05 and abs(t["top"] - top) < 0.05, f"inconsistent georef for {tid}"
                t["pos"] |= d["n_polys_in_tile"] > 0
                t["n_pairs"] += 1
                n_pairs[split] += 1
            if i % 100 == 0:
                print(f"  index {split} {i}/{len(paths)}  {time.time() - t0:.0f}s", flush=True)
    for t in tiles.values():
        t["cx"], t["cy"] = t["left"] + TILE_M / 2, t["top"] - TILE_M / 2
        t["block"] = f"bx_{math.floor(t['cx'] / BLOCK_M)}_by_{math.floor(t['cy'] / BLOCK_M)}"

    # frozen rule: blocks in MD5 order until they hold >= 15 % of the polygon tiles
    n_pos_tiles = sum(t["pos"] for t in tiles.values())
    blocks = defaultdict(list)
    for tid, t in tiles.items():
        blocks[t["block"]].append(tid)
    order = sorted(blocks, key=lambda b: hashlib.md5(b.encode()).hexdigest())
    test_blocks, got = [], 0
    for b in order:
        if got >= TEST_FRAC_POS_TILES * n_pos_tiles:
            break
        test_blocks.append(b)
        got += sum(tiles[tid]["pos"] for tid in blocks[b])
    test_tiles = {tid for b in test_blocks for tid in blocks[b]}

    # buffer: non-test tiles whose centre is within 1,200 m of a test-tile centre
    test_xy = [(tiles[t]["cx"], tiles[t]["cy"]) for t in test_tiles]
    by_cell = defaultdict(list)
    for x, y in test_xy:
        by_cell[(math.floor(x / BUFFER_M), math.floor(y / BUFFER_M))].append((x, y))
    buffer_tiles = set()
    for tid, t in tiles.items():
        if tid in test_tiles:
            continue
        cx, cy = math.floor(t["cx"] / BUFFER_M), math.floor(t["cy"] / BUFFER_M)
        near = (p for dx in (-1, 0, 1) for dy in (-1, 0, 1) for p in by_cell.get((cx + dx, cy + dy), ()))
        if any(math.hypot(t["cx"] - x, t["cy"] - y) <= BUFFER_M + 1e-6 for x, y in near):
            buffer_tiles.add(tid)

    def assign(tid):
        if tid in test_tiles:
            return "test"
        if tid in buffer_tiles:
            return None
        return tiles[tid]["split"]

    summary = defaultdict(lambda: {"tiles": 0, "pos_tiles": 0, "pairs": 0})
    for tid, t in tiles.items():
        s = assign(tid) or "buffer_excluded"
        summary[s]["tiles"] += 1; summary[s]["pos_tiles"] += t["pos"]; summary[s]["pairs"] += t["n_pairs"]
    total = n_pairs["train"] + n_pairs["val"]
    assert sum(v["pairs"] for v in summary.values()) == total, "pairs do not partition"
    assert sum(v["tiles"] for v in summary.values()) == len(tiles), "tiles do not partition"
    index = {
        "source": a.src, "source_shards": {s: len(v) for s, v in src.items()},
        "source_pairs": n_pairs, "tiles": len(tiles), "polygon_tiles": n_pos_tiles,
        "test_blocks": test_blocks, "test_polygon_tiles": got,
        "test_polygon_tile_share": got / max(1, n_pos_tiles),
        "summary": dict(summary),
        "rule": "6 km blocks of tile centres (EPSG:25832), MD5('bx_{col}_by_{row}') order, until >= 15 % of polygon "
                "tiles; buffer = non-test tiles with centre <= 1,200 m from a test-tile centre",
        "index_seconds": round(time.time() - t0),
    }
    with open(os.path.join(a.out, "index.json"), "w") as f:
        json.dump(index, f, indent=2)
    with open(os.path.join(a.out, "tile_assignment.tsv"), "w") as f:
        f.write("tile_id\tv2_split\tv3_split\tblock\tcx\tcy\tpolygon_tile\tpairs\n")
        for tid in sorted(tiles):
            t = tiles[tid]
            f.write(f"{tid}\t{t['split']}\t{assign(tid) or 'buffer_excluded'}\t{t['block']}\t{t['cx']:.2f}\t{t['cy']:.2f}\t{int(t['pos'])}\t{t['n_pairs']}\n")
    print(json.dumps(index, indent=2), flush=True)
    if a.index_only:
        return

    # ---------------- phase 2: write, fixed order (source split, sorted shard name, tar order)
    writers = {s: ShardWriter(a.out, s) for s in ("train", "val", "test")}
    pos_pairs = defaultdict(int)
    for split in ("train", "val"):
        for i, p in enumerate(src[split]):
            for key, parts in iter_samples(p):
                d = json.loads(parts["json"])
                s = assign(d["tile_id"])
                if s is None:
                    continue
                d["v2_split"], d["split"], d["v3_block"] = d["split"], s, tiles[d["tile_id"]]["block"]
                parts = dict(parts); parts["json"] = json.dumps(d, sort_keys=True).encode()
                writers[s].write(key, parts)
                pos_pairs[s] += d["pos_frac"] >= 0.005
            if i % 50 == 0:
                print(f"  write {split} {i}/{len(src[split])}  {time.time() - t0:.0f}s", flush=True)
    for w in writers.values():
        w.close()
    for s, w in writers.items():
        assert w.count == summary[s]["pairs"], f"{s}: wrote {w.count}, expected {summary[s]['pairs']}"

    manifest = dict(index)
    manifest["written"] = {s: {"pairs": w.count, "positive_pairs": pos_pairs[s], "shards": len(w.paths)}
                           for s, w in writers.items()}
    manifest["shard_md5"] = {os.path.relpath(p, a.out): md5_file(p) for w in writers.values() for p in w.paths}
    manifest["total_seconds"] = round(time.time() - t0)
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    with open(os.path.join(a.out, "SHARDS.md5"), "w") as f:
        for rel, h in sorted(manifest["shard_md5"].items()):
            f.write(f"{h}  {rel}\n")
    print(json.dumps(manifest["written"], indent=2))
    print("DONE", manifest["total_seconds"], "s")


if __name__ == "__main__":
    main()
