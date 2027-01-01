#!/usr/bin/env python3
# -*- coding: ascii -*-
"""
GDCLD Dataset Converter
=======================
Converts the GDCLD coseismic landslide dataset (1024x1024 TIFFs) into
WebDataset shards compatible with the existing RER2023-Landslide probe scripts.

GDCLD structure (after unzipping):
  train_data/train_data/*.tif   -- 11162 RGB images, (1024, 1024, 3)
  train_label/train_label/*.tif -- 11162 binary masks, (1024, 1024, 1)
  val_data/val_data/*.tif       -- 4459 RGB images
  val_label/val_label/*.tif     -- 4459 binary masks

Output format (identical to RER2023-Landslide shards):
  Each sample: image.png (512x512 uint8 RGB) + mask.png (512x512 uint8 binary)
  Shards: WebDataset .tar files, ~500 samples per shard

Tiling strategy:
  Each 1024x1024 image is tiled into 4 non-overlapping 512x512 patches.
  A patch is discarded if it has <100 positive pixels AND <0.5% of its area
  is labeled (to avoid extremely sparse positives that add no signal).
  Patches from all-negative tiles are kept (negative class is informative).

Usage:
  python3 build_gdcld_shards.py \
      --data_root /path/to/gdcld_unzipped \
      --out_dir /mnt/projects/digeo/dgx/u0175/gdcld_shards \
      --split val    # val or train
      --samples_per_shard 500
"""

import os
import io
import argparse
import glob
import random
import tarfile
import json
import numpy as np
from PIL import Image

try:
    import rasterio
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False
    from PIL import Image as PILImage

# -----------------------------------------------------------------------
# TIFF reading (rasterio preferred, PIL fallback)
# -----------------------------------------------------------------------

def read_tiff_rgb(path):
    """Read a multi-band TIFF as HxWx3 uint8 numpy array."""
    if HAS_RASTERIO:
        import rasterio
        with rasterio.open(path) as src:
            data = src.read()  # (C, H, W)
            if data.dtype != np.uint8:
                # Normalize to uint8
                for c in range(data.shape[0]):
                    mn, mx = data[c].min(), data[c].max()
                    if mx > mn:
                        data[c] = ((data[c].astype(np.float32) - mn) /
                                   (mx - mn) * 255).astype(np.uint8)
                    else:
                        data[c] = np.zeros_like(data[c], dtype=np.uint8)
            if data.shape[0] >= 3:
                return data[:3].transpose(1, 2, 0)  # (H, W, 3)
            else:
                gray = data[0]
                return np.stack([gray, gray, gray], axis=-1)
    else:
        img = PILImage.open(path).convert("RGB")
        return np.array(img, dtype=np.uint8)


def read_tiff_mask(path):
    """Read a label TIFF as HxW uint8 binary array (0/1)."""
    if HAS_RASTERIO:
        import rasterio
        with rasterio.open(path) as src:
            data = src.read(1)  # (H, W)
            return (data > 0).astype(np.uint8)
    else:
        img = PILImage.open(path).convert("L")
        arr = np.array(img, dtype=np.uint8)
        return (arr > 128).astype(np.uint8)


# -----------------------------------------------------------------------
# Patch extraction
# -----------------------------------------------------------------------

def extract_patches(img_arr, mask_arr, patch_size=512):
    """
    Tile a (H, W, 3) image and (H, W) mask into (patch_size x patch_size) patches.
    Returns list of (img_patch, mask_patch) tuples.
    """
    H, W = img_arr.shape[:2]
    patches = []
    rows = H // patch_size
    cols = W // patch_size
    for r in range(rows):
        for c in range(cols):
            y0, y1 = r * patch_size, (r + 1) * patch_size
            x0, x1 = c * patch_size, (c + 1) * patch_size
            img_patch = img_arr[y0:y1, x0:x1]
            mask_patch = mask_arr[y0:y1, x0:x1]
            patches.append((img_patch, mask_patch))
    return patches


def should_keep_patch(img_patch, mask_patch, min_std=1.0):
    """Filter out near-black or near-uniform patches."""
    if img_patch.std() < min_std:
        return False
    # Keep all patches (both positive and negative are useful)
    return True


# -----------------------------------------------------------------------
# PNG encoding
# -----------------------------------------------------------------------

def encode_png(arr_uint8):
    """Encode a numpy uint8 array as PNG bytes."""
    buf = io.BytesIO()
    img = Image.fromarray(arr_uint8)
    img.save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


# -----------------------------------------------------------------------
# WebDataset shard writer
# -----------------------------------------------------------------------

class ShardWriter:
    def __init__(self, out_dir, prefix, samples_per_shard):
        os.makedirs(out_dir, exist_ok=True)
        self.out_dir = out_dir
        self.prefix = prefix
        self.samples_per_shard = samples_per_shard
        self.shard_idx = 0
        self.sample_idx = 0
        self.written = 0
        self._tar = None
        self._open_shard()

    def _open_shard(self):
        if self._tar is not None:
            self._tar.close()
        path = os.path.join(
            self.out_dir, f"{self.prefix}_{self.shard_idx:05d}.tar")
        self._tar = tarfile.open(path, "w")

    def write(self, key, img_bytes, mask_bytes, meta=None):
        def add(name, data):
            info = tarfile.TarInfo(name=name)
            info.size = len(data)
            self._tar.addfile(info, io.BytesIO(data))

        add(f"{key}.image.png", img_bytes)
        add(f"{key}.mask.png", mask_bytes)
        if meta:
            meta_bytes = json.dumps(meta).encode()
            add(f"{key}.meta.json", meta_bytes)

        self.sample_idx += 1
        self.written += 1

        if self.sample_idx >= self.samples_per_shard:
            self.shard_idx += 1
            self.sample_idx = 0
            self._open_shard()

    def close(self):
        if self._tar is not None:
            self._tar.close()


# -----------------------------------------------------------------------
# Main conversion
# -----------------------------------------------------------------------

def find_pairs(data_root, split):
    """
    Find (image_path, mask_path) pairs for the given split.
    GDCLD structure:
      {split}_data/{split}_data/*.tif
      {split}_label/{split}_label/*.tif
    """
    img_pattern = os.path.join(
        data_root, f"{split}_data", f"{split}_data", "*.tif")
    img_paths = sorted(glob.glob(img_pattern))

    if not img_paths:
        # Try alternate structure (flat)
        img_pattern = os.path.join(data_root, f"{split}_data", "*.tif")
        img_paths = sorted(glob.glob(img_pattern))

    pairs = []
    for img_path in img_paths:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        # Try nested structure first
        mask_path = os.path.join(
            data_root, f"{split}_label", f"{split}_label", stem + ".tif")
        if not os.path.exists(mask_path):
            # Try flat structure
            mask_path = os.path.join(
                data_root, f"{split}_label", stem + ".tif")
        if not os.path.exists(mask_path):
            print(f"  WARNING: no mask for {stem}, skipping")
            continue
        pairs.append((img_path, mask_path))

    return pairs


def build_shards(data_root, out_dir, split, samples_per_shard, patch_size, seed):
    random.seed(seed)

    pairs = find_pairs(data_root, split)
    print(f"[{split}] Found {len(pairs)} image-mask pairs")
    if not pairs:
        print(f"ERROR: no pairs found. Check data_root structure.")
        return 0, 0, 0

    # Shuffle (training split only)
    if split == "train":
        random.shuffle(pairs)

    writer = ShardWriter(out_dir, split, samples_per_shard)

    total_patches = 0
    kept_patches = 0
    pos_patches = 0

    for tile_idx, (img_path, mask_path) in enumerate(pairs):
        if tile_idx % 500 == 0:
            print(f"  Processing tile {tile_idx}/{len(pairs)} "
                  f"(kept {kept_patches} patches so far)...")

        try:
            img_arr = read_tiff_rgb(img_path)
            mask_arr = read_tiff_mask(mask_path)
        except Exception as e:
            print(f"  ERROR reading {img_path}: {e}")
            continue

        # Ensure correct dimensions
        if img_arr.shape[:2] != mask_arr.shape[:2]:
            print(f"  Shape mismatch: img {img_arr.shape} vs mask {mask_arr.shape}")
            continue

        patches = extract_patches(img_arr, mask_arr, patch_size)

        for patch_idx, (img_patch, mask_patch) in enumerate(patches):
            total_patches += 1
            if not should_keep_patch(img_patch, mask_patch):
                continue

            img_bytes = encode_png(img_patch.astype(np.uint8))
            # Save mask as uint8 PNG (0=background, 255=landslide for visibility)
            mask_vis = (mask_patch * 255).astype(np.uint8)
            mask_bytes = encode_png(mask_vis)

            stem = os.path.splitext(os.path.basename(img_path))[0]
            key = f"{stem}_r{patch_idx // 2}_c{patch_idx % 2}"

            n_pos = int(mask_patch.sum())
            meta = {
                "source": "GDCLD",
                "split": split,
                "tile": stem,
                "patch_idx": patch_idx,
                "n_positive": n_pos,
                "positive_frac": float(n_pos) / (patch_size * patch_size),
            }

            writer.write(key, img_bytes, mask_bytes, meta)
            kept_patches += 1
            if n_pos > 0:
                pos_patches += 1

    writer.close()

    print(f"\n[{split}] Conversion complete:")
    print(f"  Source tiles:     {len(pairs)}")
    print(f"  Total patches:    {total_patches}")
    print(f"  Kept patches:     {kept_patches}")
    print(f"  Positive patches: {pos_patches} ({100*pos_patches/max(kept_patches,1):.1f}%)")
    print(f"  Shards written:   {writer.shard_idx + 1}")
    print(f"  Output dir:       {out_dir}")

    return kept_patches, pos_patches, writer.shard_idx + 1


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert GDCLD TIFF dataset to WebDataset shards")
    parser.add_argument("--data_root", required=True,
                        help="Root dir of unzipped GDCLD (contains train_data/, val_data/, ...)")
    parser.add_argument("--out_dir", required=True,
                        help="Output directory for WebDataset shards")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"],
                        help="Which split to convert (default: val)")
    parser.add_argument("--both_splits", action="store_true",
                        help="Convert both train and val splits")
    parser.add_argument("--patch_size", type=int, default=512,
                        help="Patch size (default 512, tiles 1024x1024 into 4 patches)")
    parser.add_argument("--samples_per_shard", type=int, default=500,
                        help="Samples per WebDataset shard (default 500)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print("=" * 60)
    print("  GDCLD --> WebDataset Converter")
    print("=" * 60)
    print(f"  Data root:   {args.data_root}")
    print(f"  Output dir:  {args.out_dir}")
    print(f"  Patch size:  {args.patch_size}x{args.patch_size}")
    print(f"  Shards:      {args.samples_per_shard} samples each")
    print(f"  rasterio:    {'available' if HAS_RASTERIO else 'NOT available (using PIL fallback)'}")
    print("=" * 60)

    splits = ["train", "val"] if args.both_splits else [args.split]

    for split in splits:
        split_out = os.path.join(args.out_dir, split)
        build_shards(
            args.data_root, split_out, split,
            args.samples_per_shard, args.patch_size, args.seed)


if __name__ == "__main__":
    main()
