import io
import json
import tarfile
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio

ROOT = Path("/mnt/projects/digeo/dgx/u0175/datasets_transfer/landslide70k_Mzip_20261208/Landslide70K")
OUT = Path("/mnt/projects/digeo/dgx/u0175/trial14_ijepa/transfer_data_v3/landslide70k_test")
OUT_VAL = OUT / "val"
OUT_VAL.mkdir(parents=True, exist_ok=True)

SHARD_SIZE = 128
TARGET_SIZE = 512

for p in OUT_VAL.glob("*.tar"):
    p.unlink()

def read_raster(path: Path):
    if path.suffix.lower() in [".tif", ".tiff"]:
        with rasterio.open(path) as src:
            return src.read()
    arr = np.array(Image.open(path))
    if arr.ndim == 2:
        return arr
    return np.transpose(arr, (2, 0, 1))

def to_rgb_uint8(arr):
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.shape[-1] > 3:
        arr = arr[..., :3]
    if arr.shape[-1] == 1:
        arr = np.repeat(arr, 3, axis=-1)

    arr = arr.astype(np.float32)

    if arr.max() <= 1.5 and arr.min() >= -0.1:
        out = np.clip(arr[..., :3] * 255, 0, 255).astype(np.uint8)
    else:
        out = np.zeros_like(arr[..., :3], dtype=np.uint8)
        for c in range(3):
            band = arr[..., c]
            lo, hi = np.percentile(band, [2, 98])
            if hi <= lo:
                lo, hi = float(band.min()), float(band.max())
                if hi <= lo:
                    hi = lo + 1
            out[..., c] = np.clip((band - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)

    return np.array(Image.fromarray(out).resize((TARGET_SIZE, TARGET_SIZE), Image.BILINEAR), dtype=np.uint8)

def to_mask_uint8(arr):
    if arr.ndim == 3:
        arr = np.transpose(arr, (1, 2, 0))
        gray = arr[..., :3].mean(axis=-1)
    else:
        gray = arr

    vals = np.unique(gray)
    if vals.max() <= 1:
        mask = (gray > 0).astype(np.uint8) * 255
    else:
        white_frac = float((gray > 128).sum()) / gray.size
        if white_frac > 0.50:
            mask = (gray < 128).astype(np.uint8) * 255
        else:
            mask = (gray > 128).astype(np.uint8) * 255

    return np.array(Image.fromarray(mask.astype(np.uint8)).resize((TARGET_SIZE, TARGET_SIZE), Image.NEAREST), dtype=np.uint8)

def png_bytes(arr):
    bio = io.BytesIO()
    Image.fromarray(arr).save(bio, format="PNG")
    return bio.getvalue()

def add_bytes(tar, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))

def find_pairs():
    pairs = []
    for img_dir in sorted(ROOT.glob("*/*/test/images")):
        label_dir = img_dir.parent / "labels"
        if not label_dir.exists():
            continue

        dataset = img_dir.relative_to(ROOT).parts[0]
        site = img_dir.relative_to(ROOT).parts[1]

        images = sorted([
            p for p in img_dir.iterdir()
            if p.suffix.lower() in [".tif", ".tiff", ".png", ".jpg", ".jpeg"]
        ])

        for img in images:
            lab = label_dir / img.name
            if not lab.exists():
                candidates = [
                    p for p in label_dir.glob(img.stem + ".*")
                    if p.suffix.lower() in [".tif", ".tiff", ".png", ".jpg", ".jpeg"]
                ]
                if not candidates:
                    continue
                lab = candidates[0]

            pairs.append((dataset, site, img, lab))

    return pairs

pairs = find_pairs()
print("Total pairs:", len(pairs))

bad = []
tar = None
shard_idx = -1

try:
    for i, (dataset, site, img_path, lab_path) in enumerate(pairs):
        if i % SHARD_SIZE == 0:
            if tar is not None:
                tar.close()
            shard_idx += 1
            shard_path = OUT_VAL / f"lands70k_all_test_512_{shard_idx:06d}.tar"
            print("Writing", shard_path)
            tar = tarfile.open(shard_path, "w")

        try:
            img = to_rgb_uint8(read_raster(img_path))
            lab = to_mask_uint8(read_raster(lab_path))

            key = f"lands70k512_{i:07d}"
            meta = {
                "dataset": dataset,
                "site": site,
                "split": "test",
                "source_image": str(img_path),
                "source_label": str(lab_path),
                "height": TARGET_SIZE,
                "width": TARGET_SIZE,
                "positive_pixels": int((lab > 0).sum()),
            }

            add_bytes(tar, f"{key}.image.png", png_bytes(img))
            add_bytes(tar, f"{key}.mask.png", png_bytes(lab))
            add_bytes(tar, f"{key}.json", json.dumps(meta, ensure_ascii=False).encode("utf-8"))

        except Exception as e:
            bad.append((str(img_path), str(lab_path), repr(e)))

finally:
    if tar is not None:
        tar.close()

print("Finished.")
print("Good pairs:", len(pairs) - len(bad))
print("Bad pairs:", len(bad))
print("Output:", OUT_VAL)

if bad:
    (OUT / "bad_pairs.json").write_text(json.dumps(bad, indent=2, ensure_ascii=False))
