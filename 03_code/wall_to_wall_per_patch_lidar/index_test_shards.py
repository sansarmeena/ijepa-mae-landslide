"""List every v3 test pair in shard order: key, tile_id, x, y, east, north, pos_frac. Reads json members only."""
import sys, tarfile, json, os, glob
src, out = sys.argv[1], sys.argv[2]
with open(out, "w") as f:
    f.write("shard\tkey\ttile_id\tx\ty\teast\tnorth\tpos_frac\n")
    for p in sorted(glob.glob(os.path.join(src, "test", "*.tar"))):
        with tarfile.open(p) as tf:
            for m in tf:
                if m.isfile() and m.name.endswith(".json"):
                    d = json.load(tf.extractfile(m))
                    f.write(f"{os.path.basename(p)}\t{m.name[:-5]}\t{d['tile_id']}\t{d['x']}\t{d['y']}\t{d['east']!r}\t{d['north']!r}\t{d['pos_frac']!r}\n")
print("done")
