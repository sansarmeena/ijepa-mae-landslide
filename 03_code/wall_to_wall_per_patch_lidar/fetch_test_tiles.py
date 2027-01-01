"""Download every v3 test tile (600 m, 3000 x 3000 px at 0.2 m) from RER ImageServer public/Cgr_emg_202305_RGB,
at the exact footprint recovered from the v3 test shards (left = east - 0.2 x, top = north + 0.2 y).
Writes tiles/<tile_id>.tif (deflate, EPSG:25832) and tiles/<tile_id>.tif.md5. Resumable; skips finished tiles."""
import sys, os, io, csv, time, hashlib, threading, numpy as np, requests, rasterio
from rasterio.transform import from_origin
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
URL = "https://servizigis.regione.emilia-romagna.it/arcgis/rest/services/public/Cgr_emg_202305_RGB/ImageServer/exportImage"
RES, N = 0.2, 3000
def tile_origins(index_tsv):
    o = {}
    for r in csv.DictReader(open(index_tsv), delimiter="\t"):
        left = float(r["east"]) - int(r["x"]) * RES; top = float(r["north"]) + int(r["y"]) * RES
        if r["tile_id"] in o:
            l0, t0 = o[r["tile_id"]]; assert abs(l0 - left) < 0.01 and abs(t0 - top) < 0.01, r["tile_id"]
        else: o[r["tile_id"]] = (left, top)
    return o
def fetch(left, top):
    p = dict(bbox=f"{left},{top - N*RES},{left + N*RES},{top}", bboxSR=25832, imageSR=25832, size=f"{N},{N}",
             format="tiff", pixelType="U8", interpolation="RSP_NearestNeighbor", compression="None", f="image")
    for k in range(6):
        try:
            r = requests.get(URL, params=p, timeout=300); r.raise_for_status()
            a = np.array(Image.open(io.BytesIO(r.content)).convert("RGB"))
            assert a.shape == (N, N, 3), a.shape
            return a
        except Exception as e:
            err = e; time.sleep(10 * (k + 1))
    raise err
def one(tid, left, top, out):
    path = os.path.join(out, tid + ".tif")
    if os.path.exists(path + ".md5"): return "skip"
    a = fetch(left, top)
    tmp = path + ".part"
    with rasterio.open(tmp, "w", driver="GTiff", width=N, height=N, count=3, dtype="uint8", crs="EPSG:25832",
                       transform=from_origin(left, top, RES, RES), compress="deflate", tiled=True) as dst:
        dst.write(a.transpose(2, 0, 1))
    os.replace(tmp, path)
    open(path + ".md5", "w").write(hashlib.md5(open(path, "rb").read()).hexdigest() + "\n")
    return "ok"
if __name__ == "__main__":
    index_tsv, out, workers = sys.argv[1], sys.argv[2], int(sys.argv[3])
    only = sys.argv[4:] or None
    os.makedirs(out, exist_ok=True)
    o = tile_origins(index_tsv)
    todo = sorted(only or o)
    print(len(o), "tiles in index;", len(todo), "to process", flush=True)
    t0 = time.time(); done = [0]; lock = threading.Lock()
    def job(tid):
        s = one(tid, *o[tid], out)
        with lock:
            done[0] += 1
            if done[0] % 25 == 0 or len(todo) < 25:
                print(f"{done[0]}/{len(todo)} {tid} {s} {time.time() - t0:.0f}s", flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(job, todo))
    print("DONE", time.time() - t0)
