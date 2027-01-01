#!/usr/bin/env python3
"""Section 6 item 6 (transfer): pixel counts of the saved FINAL-epoch p100 decoders on GDCLD and Landslide70K.

A thin wrapper around eval_perpatch_v3.py, which is imported and NOT changed (the code of items 5 and 7: encoder
built as probe_v3.py builds it, pl.seed_everything(seed) first, decoder_final.pt loaded strictly, eval mode,
bf16 autocast, the probe's own evaluation loader, every patch once). Two things differ, both set here:
  1. FRACS = ["p100"]: only the p100 decoders are evaluated (Section 6 item 6). No other fraction is run.
  2. decode(): the GDCLD shards name their metadata member "meta.json" where the v3 and Landslide70K shards use
     "json". The image and mask decoding is the same code (mask > 128; both sets store masks as 0/255).
Output, as for items 5 and 7: <out>/<enc>/<dataset>[_g<i>]_rank<r>.npz with keys, pos_frac (-1 here),
n_valid and counts[patch, decoder, (tp, fp, fn, tn)], plus decoders[_g<i>].json.

torchrun --nproc_per_node=2 eval_transfer_v3.py --encoder ijepa_gpuh2165 --table probe_runs_v3_ijepa_gpuh2165.tsv \
    --dataset gdcld=/.../transfer_data_v3/gdcld_val/val --dataset l70k=/.../transfer_data_v3/landslide70k_test/val \
    --out /.../transfer_v3
"""
import io, json, sys
import numpy as np
from PIL import Image

sys.path.insert(0, "/mnt/projects/digeo/dgx/u0175/trial14_ijepa")
import eval_perpatch_v3 as EP                    # unchanged (MD5 recorded in Section 10)

EP.FRACS = ["p100"]


def decode(parts):
    img = np.array(Image.open(io.BytesIO(parts["image.png"])).convert("RGB"))
    mask = np.array(Image.open(io.BytesIO(parts["mask.png"]))) > 128
    valid = (np.array(Image.open(io.BytesIO(parts["valid.png"]))) > 128) if "valid.png" in parts else np.ones_like(mask)
    meta = json.loads(parts["json"] if "json" in parts else parts["meta.json"])
    return img, mask, valid, meta


EP.decode = decode                               # decode_wds() looks the name up at call time

if __name__ == "__main__":
    EP.main()
