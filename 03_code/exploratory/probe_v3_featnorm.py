# EXPLORATORY VARIANT of probe_v3.py (MD5 d5b37a70), 2026-10-29, NOT pre-registered: the only change is an
# affine-free BatchNorm2d on each of the 4 encoder stages before the UPerNet decoder (FeatNormUPerNetDecoder),
# to test whether the fork-recipe MAE scores below random because 3 channels dominate the feature variance.
#!/usr/bin/env python3
# -*- coding: ascii -*-
"""
ChronoSat MAE Landslide Probe -- UPerNet Decoder Variant
=========================================================

probe_v3.py: the protocol-A probe of landslide_probe_upernet.py (MD5 abea6215...) with
ONLY the changes the frozen pre-registration (PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md)
requires. Encoder, decoder, loss, optimiser and schedule code are unchanged.
  - --seed: seeds decoder init, data order and (with --random_encoder) the encoder weights
  - evaluation loaders keep incomplete batches, so every patch is evaluated
  - no sanity-check validation; no full-model checkpoints (decoder state only)
  - after training: test evaluation at the FINAL epoch (primary), then with the decoder
    of the best validation epoch (secondary), plus optional external sets (--extra_eval)
  - results written to --results_json; torch.load uses weights_only=False (own checkpoints)
  - strict encoder loading: any missing encoder key aborts the run

Same MAE encoder as landslide_probe.py (depth=48, frozen by default),
but with a larger UPerNet-style decoder (~40M params) instead of the
original lightweight FPN (~4.3M params).

Rationale: full fine-tune of 867M encoder gave IoU 0.4233 vs 0.4232
frozen -- decoder capacity is the bottleneck, not encoder features.

Decoder: PPM (Pyramid Pooling Module) on deepest features + FPN lateral
connections + convolutional fusion head. Standard UPerNet recipe.

Architecture summary:
  Encoder:  ChronoSatEncoder, depth=48, dim=1280, 867M params (frozen)
  Features: extracted at layers [11, 23, 35, 47]  (4 stages)
  Decoder:  PPM + FPN + fusion head, ~40M params
  Head:     1x1 conv -> 2 classes (bg + landslide)

Usage:
    torchrun --nproc_per_node=4 landslide_probe_upernet.py \\
        --ckpt <MAE_CHECKPOINT> \\
        --mode frozen_decoder \\
        --epochs 10 \\
        --steps_per_epoch 500 \\
        --batch_size 16
"""

import os, sys, io, argparse, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import webdataset as wds
from torch.utils.data import DataLoader
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from pytorch_lightning.loggers import CSVLogger
from PIL import Image

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "max_split_size_mb:512"
torch.set_float32_matmul_precision("high")

# Same /dev/shm guard as trial14_ijepa.py (2026-10-23): on poddgx03 a worker's shared-memory file
# sometimes disappears before the worker unlinks it, and the batch is lost (8 probe tasks failed this
# way, 21-23 Oct). The failed share leaves the original storage untouched, so it is retried with a
# new file; a batch lost anyway raises after LOADER_TIMEOUT_S instead of hanging. No numerical change.
_ORIG_SHARE_FD = torch.UntypedStorage._share_fd_cpu_
SHM_RETRIES = 5
LOADER_TIMEOUT_S = 900

def _share_fd_cpu_retry(self, *args, **kwargs):
    for attempt in range(SHM_RETRIES):
        try:
            return _ORIG_SHARE_FD(self, *args, **kwargs)
        except RuntimeError as e:
            if "could not unlink the shared memory file" not in str(e) or attempt == SHM_RETRIES - 1:
                raise
            print(f"[SHM] pid {os.getpid()}: {e} -- retry {attempt + 1}", file=sys.stderr, flush=True)
            time.sleep(0.05 * (attempt + 1))

torch.UntypedStorage._share_fd_cpu_ = _share_fd_cpu_retry


# -----------------------------------------------------------------------------
# ENCODER (matches trial12c_mae.py architecture)
# -----------------------------------------------------------------------------
class SwiGLU(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None):
        super().__init__()
        hidden_features = hidden_features or in_features
        out_features = out_features or in_features
        self.w1 = nn.Linear(in_features, hidden_features, bias=False)
        self.w2 = nn.Linear(in_features, hidden_features, bias=False)
        self.w3 = nn.Linear(hidden_features, out_features, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class SpatialFlashBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = SwiGLU(dim, int(dim * 8 / 3))
        self.heads = heads

    def forward(self, x):
        B, N, C = x.shape
        qkv = (self.qkv(self.norm1(x))
               .reshape(B, N, 3, self.heads, C // self.heads)
               .permute(2, 0, 3, 1, 4))
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + attn.transpose(1, 2).reshape(B, N, C)
        x = x + self.mlp(self.norm2(x))
        return x


class MAEBlock(nn.Module):
    """Matches ChronoSatHybridBlock but Mamba is stripped (T=1 always)."""
    def __init__(self, dim, heads):
        super().__init__()
        self.spatial = SpatialFlashBlock(dim, heads)

    def forward(self, x):
        return self.spatial(x)


class ChronoSatEncoder(nn.Module):
    """Emits feature maps at 4 stages for UPerNet decoder."""
    def __init__(self, dim=1280, patch_size=16, img_size=512, depth=48, heads=16,
                 feature_stages=(11, 23, 35, 47)):
        super().__init__()
        self.patch_embed = nn.Conv2d(3, dim, patch_size, patch_size)
        self.num_patches = (img_size // patch_size) ** 2
        self.grid_size = img_size // patch_size
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([MAEBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.feature_stages = feature_stages
        self.dim = dim

    def forward(self, imgs):
        x = self.patch_embed(imgs).flatten(2).transpose(1, 2) + self.pos_embed
        features = []
        for i, blk in enumerate(self.blocks):
            x = blk(x)
            if i in self.feature_stages:
                B, N, C = x.shape
                feat = x.transpose(1, 2).reshape(B, C, self.grid_size, self.grid_size)
                features.append(feat)
        return features


# -----------------------------------------------------------------------------
# UPerNet Decoder (~40M params)
# -----------------------------------------------------------------------------

def default_feature_stages(depth):
    """Return 4 encoder stages for UPerNet, scaled to encoder depth."""
    if depth == 48:
        return (11, 23, 35, 47)
    if depth == 36:
        return (8, 17, 26, 35)
    if depth == 24:
        return (5, 11, 17, 23)
    if depth == 12:
        return (2, 5, 8, 11)
    raise ValueError(f"Unsupported encoder_depth={depth}; use 12, 24, 36, or 48.")


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size, padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.GELU()

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class PPM(nn.Module):
    """Pyramid Pooling Module -- captures multi-scale context."""
    def __init__(self, in_ch, out_ch, pool_sizes=(1, 2, 3, 6)):
        super().__init__()
        self.stages = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(ps),
                nn.Conv2d(in_ch, out_ch, 1, bias=False),
                nn.BatchNorm2d(out_ch),
                nn.GELU(),
            ) for ps in pool_sizes
        ])
        self.fuse = ConvBNReLU(in_ch + out_ch * len(pool_sizes), out_ch, 3, padding=1)

    def forward(self, x):
        h, w = x.shape[2:]
        outs = [x]
        for stage in self.stages:
            out = stage(x)
            out = F.interpolate(out, size=(h, w), mode="bilinear", align_corners=False)
            outs.append(out)
        return self.fuse(torch.cat(outs, dim=1))


class UPerNetDecoder(nn.Module):
    """UPerNet: PPM on deepest features + FPN lateral connections + fusion head.

    Target: ~40M params (vs ~4.3M for lightweight FPN).
    """
    def __init__(self, in_dim=1280, fpn_dim=512, ppm_pool_sizes=(1, 2, 3, 6),
                 num_classes=2):
        super().__init__()
        # PPM on deepest feature (stage 4)
        self.ppm = PPM(in_dim, fpn_dim, pool_sizes=ppm_pool_sizes)

        # FPN lateral + output convs for stages 1, 2, 3
        self.fpn_in = nn.ModuleList([
            ConvBNReLU(in_dim, fpn_dim, 1, padding=0) for _ in range(3)
        ])
        self.fpn_out = nn.ModuleList([
            ConvBNReLU(fpn_dim, fpn_dim, 3, padding=1) for _ in range(3)
        ])

        # Fusion head combines all 4 levels
        self.fusion = nn.Sequential(
            ConvBNReLU(fpn_dim * 4, fpn_dim, 3, padding=1),
            ConvBNReLU(fpn_dim, fpn_dim, 3, padding=1),
        )

        # Prediction head
        self.dropout = nn.Dropout2d(0.1)
        self.head = nn.Conv2d(fpn_dim, num_classes, 1)

    def forward(self, features, target_size):
        # features: list of 4 tensors from stages [11, 23, 35, 47]
        # f1 = shallow, f4 = deepest
        f1, f2, f3, f4 = features

        # PPM on deepest
        p4 = self.ppm(f4)

        # FPN top-down pathway
        laterals = [self.fpn_in[i](f) for i, f in enumerate([f1, f2, f3])]
        fpn_features = [p4]

        # Top-down: start from p4, add to f3, then f2, then f1
        x = p4
        for i in range(2, -1, -1):
            lateral = laterals[i]
            x = F.interpolate(x, size=lateral.shape[2:], mode="bilinear", align_corners=False)
            x = x + lateral
            fpn_features.insert(0, self.fpn_out[i](x))

        # Upsample all FPN levels to finest resolution and concat
        finest_size = fpn_features[0].shape[2:]
        aligned = [fpn_features[0]]
        for f in fpn_features[1:]:
            aligned.append(F.interpolate(f, size=finest_size, mode="bilinear", align_corners=False))
        fused = self.fusion(torch.cat(aligned, dim=1))

        # Predict and upsample to target size
        logits = self.head(self.dropout(fused))
        logits = F.interpolate(logits, size=target_size, mode="bilinear", align_corners=False)
        return logits


class FeatNormUPerNetDecoder(UPerNetDecoder):
    """EXPLORATORY: per-channel standardisation (affine-free BatchNorm2d) of each encoder stage, then UPerNet.
    Inside the decoder so its running statistics are saved, restored and evaluated with the decoder."""
    def __init__(self, in_dim=1280, **kw):
        super().__init__(in_dim=in_dim, **kw)
        self.feat_norm = nn.ModuleList([nn.BatchNorm2d(in_dim, affine=False) for _ in range(4)])

    def forward(self, features, target_size):
        return super().forward([n(f) for n, f in zip(self.feat_norm, features)], target_size)


# -----------------------------------------------------------------------------
# LIGHTNING MODULE
# -----------------------------------------------------------------------------
class MAELandslideProbeUPerNet(pl.LightningModule):
    def __init__(self, ckpt_path, mode="frozen_decoder",
                 lr=1e-4, weight_decay=0.01, pos_weight=3.0, fpn_dim=512,
                 encoder_depth=48, random_encoder=False, ablation_name=None):
        super().__init__()
        self.save_hyperparameters()
        self.encoder_depth = encoder_depth
        self.random_encoder = random_encoder
        self.ablation_name = ablation_name or (
            "random_48L" if random_encoder else f"mae_{encoder_depth}L"
        )
        self.feature_stages = default_feature_stages(encoder_depth)

        self.encoder = ChronoSatEncoder(dim=1280, patch_size=16, img_size=512,
                                        depth=encoder_depth, heads=16,
                                        feature_stages=self.feature_stages)
        self.decoder = FeatNormUPerNetDecoder(in_dim=1280, fpn_dim=fpn_dim, num_classes=2)
        self._load_pretrained(ckpt_path)

        if mode == "frozen_decoder":
            for p in self.encoder.parameters():
                p.requires_grad = False
            self.encoder.eval()
        elif mode == "full_finetune":
            pass
        else:
            raise ValueError("mode must be frozen_decoder or full_finetune")

        self.val_tp = self.val_fp = self.val_fn = self.val_tn = 0
        self.eval_prefix = "val"          # "val" during fit; set to e.g. "test_final" for the final evaluations
        self.last_eval = None             # counts and metrics of the last evaluation pass
        self.val_history = []             # per-epoch validation metrics during fit
        self.best_val_iou, self.best_epoch, self.best_decoder = -1.0, None, None

    def _load_pretrained(self, ckpt_path):
        rank = int(os.environ.get("LOCAL_RANK", 0))

        if self.random_encoder:
            if rank == 0:
                print("[INIT] RANDOM ENCODER ABLATION: checkpoint loading skipped")
                print("       Ablation: " + str(self.ablation_name))
                print("       Encoder depth: " + str(self.encoder_depth))
                print("       Feature stages: " + str(self.feature_stages))
            return

        if rank == 0:
            print("[INIT] Loading MAE encoder from: " + ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["state_dict"] if "state_dict" in ckpt else ckpt

        # MAE checkpoint has encoder.X and decoder.X keys
        # We want only encoder.X, remap to our encoder namespace
        encoder_state = {}
        dropped_mamba = 0
        for k, v in state_dict.items():
            if k.startswith("encoder.") or k.startswith("student."):
                sub_k = k.replace("encoder.", "").replace("student.", "")
                # Drop Mamba keys (not used at T=1 in MAE but present in checkpoint)
                if ".temporal." in sub_k:
                    dropped_mamba += 1
                    continue
                # Rename "spatial.X" -> "X" to match our MAEBlock (which wraps SpatialFlashBlock)
                if ".blocks." in sub_k and ".spatial." not in sub_k:
                    # already bare
                    pass
                # JEPA ckpt uses 'patch' + 'pos'; encoder expects 'patch_embed' + 'pos_embed'
                if sub_k == "patch.weight":
                    sub_k = "patch_embed.weight"
                elif sub_k == "patch.bias":
                    sub_k = "patch_embed.bias"
                elif sub_k == "pos":
                    sub_k = "pos_embed"
                encoder_state[sub_k] = v
            elif k.startswith("decoder."):
                pass
            else:
                pass

        # For effective-depth ablations, remove pretrained blocks beyond selected depth.
        kept_state = {}
        dropped_depth_keys = 0
        for k, v in encoder_state.items():
            if k.startswith("blocks."):
                parts = k.split(".")
                if len(parts) > 1 and parts[1].isdigit():
                    block_id = int(parts[1])
                    if block_id >= self.encoder_depth:
                        dropped_depth_keys += 1
                        continue
            kept_state[k] = v
        encoder_state = kept_state

        if rank == 0:
            print("       Encoder params loaded: " + str(len(encoder_state)))
            print("       Dropped Mamba keys:    " + str(dropped_mamba))
            print("       Dropped depth keys:    " + str(dropped_depth_keys))
            print("       Ablation:              " + str(self.ablation_name))
            print("       Encoder depth:         " + str(self.encoder_depth))
            print("       Feature stages:        " + str(self.feature_stages))

        missing, unexpected = self.encoder.load_state_dict(encoder_state, strict=False)
        if rank == 0:
            print("       Missing: " + str(len(missing)) +
                  "  Unexpected: " + str(len(unexpected)))
            if missing[:5]:
                print("       MISSING (first 5): " + str(missing[:5]))
            if unexpected[:5]:
                print("       UNEXPECTED (first 5): " + str(unexpected[:5]))
        if missing:
            raise SystemExit(f"encoder checkpoint is missing {len(missing)} keys, e.g. {missing[:3]}")

    def forward(self, x):
        if self.hparams.mode == "frozen_decoder":
            with torch.no_grad():
                features = self.encoder(x)
        else:
            features = self.encoder(x)
        logits = self.decoder(features, target_size=(x.shape[2], x.shape[3]))
        return logits

    def training_step(self, batch, batch_idx):
        imgs, masks = batch
        logits = self(imgs)
        loss = F.cross_entropy(
            logits, masks.long(),
            weight=torch.tensor([1.0, self.hparams.pos_weight], device=self.device),
        )
        self.log("train_loss", loss, prog_bar=True, sync_dist=True)
        return loss

    def validation_step(self, batch, batch_idx):
        imgs, masks = batch
        logits = self(imgs)
        preds = logits.argmax(dim=1)
        gt = masks.long()
        tp = ((preds == 1) & (gt == 1)).sum()
        fp = ((preds == 1) & (gt == 0)).sum()
        fn = ((preds == 0) & (gt == 1)).sum()
        tn = ((preds == 0) & (gt == 0)).sum()
        self.val_tp += tp.item()
        self.val_fp += fp.item()
        self.val_fn += fn.item()
        self.val_tn += tn.item()

    def on_validation_epoch_end(self):
        t = torch.tensor([self.val_tp, self.val_fp, self.val_fn, self.val_tn],
                         device=self.device, dtype=torch.float64)
        t = self.trainer.strategy.reduce(t, reduce_op="sum")
        tp, fp, fn, tn = [x.item() for x in t]
        iou = tp / (tp + fp + fn + 1e-9)
        precision = tp / (tp + fp + 1e-9)
        recall = tp / (tp + fn + 1e-9)
        f1 = 2 * precision * recall / (precision + recall + 1e-9)
        acc = (tp + tn) / (tp + tn + fp + fn + 1e-9)
        pf = self.eval_prefix
        self.log(f"{pf}_iou", iou, sync_dist=False, prog_bar=True)
        self.log(f"{pf}_f1", f1, sync_dist=False, prog_bar=True)
        self.log(f"{pf}_precision", precision, sync_dist=False)
        self.log(f"{pf}_recall", recall, sync_dist=False)
        self.log(f"{pf}_accuracy", acc, sync_dist=False)
        self.last_eval = {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
                          "iou": iou, "f1": f1, "precision": precision, "recall": recall,
                          "pixels": int(tp + fp + fn + tn)}
        if pf == "val" and not self.trainer.sanity_checking:
            self.val_history.append(dict(self.last_eval, epoch=int(self.current_epoch)))
            if iou > self.best_val_iou:                  # decoder of the best validation epoch (secondary endpoint)
                self.best_val_iou, self.best_epoch = iou, int(self.current_epoch)
                self.best_decoder = {k: v.detach().to("cpu", copy=True) for k, v in self.decoder.state_dict().items()}
        rank = int(os.environ.get("LOCAL_RANK", 0))
        if rank == 0:
            print("\n" + "-" * 50)
            print(f"  {pf.upper()} -- epoch " + str(self.current_epoch))
            print("-" * 50)
            print(f"  IoU (landslide):  {iou:.4f}")
            print(f"  F1 (landslide):   {f1:.4f}")
            print(f"  Precision:        {precision:.4f}")
            print(f"  Recall:           {recall:.4f}")
            print(f"  Accuracy:         {acc:.4f}")
            print(f"  TP: {int(tp):>10,}  FP: {int(fp):>10,}  FN: {int(fn):>10,}")
            print("-" * 50, flush=True)
        self.val_tp = self.val_fp = self.val_fn = self.val_tn = 0

    def configure_optimizers(self):
        params = [p for p in self.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(
            params, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay,
        )
        return optimizer


# -----------------------------------------------------------------------------
# DATA
# -----------------------------------------------------------------------------
def decode_sample(sample):
    img = np.array(Image.open(io.BytesIO(sample["image.png"])).convert("RGB"))
    mask = np.array(Image.open(io.BytesIO(sample["mask.png"])))
    img = torch.from_numpy(img).permute(2, 0, 1).float() / 255.0
    mask = torch.from_numpy((mask > 128).astype(np.uint8)).long()
    return img, mask


def get_dataloader(shard_glob, batch_size=16, steps_per_epoch=500, is_train=True):
    import glob
    shards = sorted(glob.glob(shard_glob))
    rank = int(os.environ.get("LOCAL_RANK", 0))
    if rank == 0:
        print("[DATA] " + str(len(shards)) + " shards: " + shard_glob)
    if is_train:
        dataset = (wds.WebDataset(shards, resampled=True, shardshuffle=True,
                                  nodesplitter=wds.split_by_node)
                   .shuffle(2000)
                   .map(decode_sample)
                   .batched(batch_size, partial=False)
                   .with_epoch(steps_per_epoch))
    else:
        dataset = (wds.WebDataset(shards, resampled=False, shardshuffle=False,
                                  nodesplitter=wds.split_by_node)
                   .map(decode_sample)
                   .batched(batch_size, partial=True))      # v3: evaluate every patch
    return DataLoader(dataset, batch_size=None, num_workers=8, timeout=LOADER_TIMEOUT_S,
                      pin_memory=True, persistent_workers=True)


# -----------------------------------------------------------------------------
# MAIN
# -----------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--mode", default="frozen_decoder",
                        choices=["frozen_decoder", "full_finetune"])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--fpn_dim", type=int, default=512,
                        help="UPerNet decoder width (default 512, ~40M params)")
    parser.add_argument("--val_data_dir", default=None)
    parser.add_argument("--data_dir",
                        default="/mnt/projects/digeo/dgx/u0175/landslide_ft_shards")
    parser.add_argument("--out_dir",
                        default="/mnt/projects/digeo/dgx/u0175/probe_runs")
    parser.add_argument("--gpus", type=int, default=4)
    parser.add_argument("--steps_per_epoch", type=int, default=500)
    parser.add_argument("--encoder_depth", type=int, default=48,
                        choices=[12, 24, 36, 48],
                        help="Encoder depth for effective-depth ablation.")
    parser.add_argument("--random_encoder", action="store_true",
                        help="Skip checkpoint loading; use randomly initialized encoder.")
    parser.add_argument("--ablation_name", type=str, default=None,
                        help="Optional explicit ablation label.")
    parser.add_argument("--seed", type=int, required=True, help="decoder seed (0, 1, 2)")
    parser.add_argument("--test_data_dir", required=True, help="folder holding test/*.tar (benchmark v3)")
    parser.add_argument("--extra_eval", action="append", default=[],
                        help="NAME=DIR with DIR/val/*.tar, evaluated with the final decoder (transfer)")
    parser.add_argument("--results_json", required=True)
    parser.add_argument("--save_final_decoder", action="store_true",
                        help="kept for compatibility; decoders are now always saved before the test evaluation")
    parser.add_argument("--eval_only", action="store_true",
                        help="skip training: load decoder_final.pt / decoder_best.pt / fit_state.json written by an "
                             "earlier run of the same task whose test evaluation failed, and evaluate only")
    args = parser.parse_args()
    if os.path.exists(args.results_json):
        raise SystemExit(f"{args.results_json} exists; refusing to overwrite a result")
    pl.seed_everything(args.seed, workers=True)

    rank = int(os.environ.get("LOCAL_RANK", 0))
    abl_tag = args.ablation_name or (
        "random_48L" if args.random_encoder else f"mae_{args.encoder_depth}L"
    )
    run_name = ("upernet_" + os.path.basename(args.ckpt).replace(".ckpt", "")
                + "_" + args.mode + f"_fpn{args.fpn_dim}" + "_" + abl_tag)
    out = os.path.join(args.out_dir, run_name)
    os.makedirs(out, exist_ok=True)

    if rank == 0:
        print("=" * 60)
        print("  MAE LANDSLIDE PROBE -- UPerNet decoder")
        print("=" * 60)
        print("  Checkpoint:      " + args.ckpt)
        print("  Mode:            " + args.mode)
        print("  Encoder:         depth=" + str(args.encoder_depth) + ", dim=1280")
        print("  Random encoder:  " + str(args.random_encoder))
        print("  Ablation:        " + str(abl_tag))
        print("  Decoder:         UPerNet, fpn_dim=" + str(args.fpn_dim))
        print("  Epochs:          " + str(args.epochs))
        print("  Steps/epoch:     " + str(args.steps_per_epoch))
        print("  Batch size:      " + str(args.batch_size))
        print("  LR:              " + str(args.lr))
        print("=" * 60, flush=True)

    model = MAELandslideProbeUPerNet(
        ckpt_path=args.ckpt, mode=args.mode,
        lr=args.lr, weight_decay=0.01, pos_weight=3.0, fpn_dim=args.fpn_dim,
        encoder_depth=args.encoder_depth,
        random_encoder=args.random_encoder,
        ablation_name=abl_tag,
    )

    if rank == 0:
        enc_p = sum(p.numel() for p in model.encoder.parameters())
        dec_p = sum(p.numel() for p in model.decoder.parameters())
        dec_trainable = sum(p.numel() for p in model.decoder.parameters() if p.requires_grad)
        print(f"\n  Encoder params:        {enc_p/1e6:.1f}M")
        print(f"  Decoder params:        {dec_p/1e6:.1f}M")
        print(f"  Decoder trainable:     {dec_trainable/1e6:.1f}M", flush=True)

    trainer = pl.Trainer(
        accelerator="gpu", devices=args.gpus,
        strategy=DDPStrategy(find_unused_parameters=(args.mode == "full_finetune"), gradient_as_bucket_view=True),
        precision="bf16-mixed",
        max_epochs=args.epochs,
        limit_train_batches=args.steps_per_epoch,
        log_every_n_steps=10,
        gradient_clip_val=1.0,
        callbacks=[LearningRateMonitor(logging_interval="step")],
        logger=CSVLogger(save_dir=out, name="logs"),
        enable_checkpointing=False, num_sanity_val_steps=0,
    )

    # 2026-10-21: two runs finished training and then hung in the test evaluation (node-local /tmp full).
    # The decoders and the fit record are now saved BEFORE the evaluation, so it can be re-run alone.
    fit_state_path = os.path.join(out, "fit_state.json")
    dec_final_path = os.path.join(out, "decoder_final.pt")
    dec_best_path = os.path.join(out, "decoder_best.pt")
    if args.eval_only:
        st = json.load(open(fit_state_path))
        model.decoder.load_state_dict(torch.load(dec_final_path, map_location="cpu", weights_only=False))
        model.best_decoder = torch.load(dec_best_path, map_location="cpu", weights_only=False)
        model.val_history, model.best_epoch, model.best_val_iou = st["val_history"], st["best_val_epoch"], st["best_val_iou"]
        final_epoch, fit_seconds = st["final_epoch"], st["fit_seconds"]
        if rank == 0:
            print(f"[EVAL ONLY] decoders and fit record from {out} (final epoch {final_epoch})", flush=True)
    else:
        train_loader = get_dataloader(
            os.path.join(args.data_dir, "train", "*.tar"),
            batch_size=args.batch_size, steps_per_epoch=args.steps_per_epoch, is_train=True)
        val_loader = get_dataloader(
            os.path.join(args.val_data_dir or args.data_dir, "val", "*.tar"),
            batch_size=args.batch_size, is_train=False)
        t0 = time.time()
        trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)
        fit_seconds = time.time() - t0
        final_epoch = int(model.current_epoch)
        if rank == 0:
            torch.save(model.decoder.state_dict(), dec_final_path)
            torch.save(model.best_decoder, dec_best_path)
            with open(fit_state_path, "w") as f:
                json.dump({"final_epoch": final_epoch, "fit_seconds": round(fit_seconds),
                           "val_history": model.val_history, "best_val_epoch": model.best_epoch,
                           "best_val_iou": model.best_val_iou}, f, indent=2)
        trainer.strategy.barrier()

    def evaluate(prefix, shard_dir):
        model.eval_prefix = prefix
        loader = get_dataloader(shard_dir, batch_size=args.batch_size, is_train=False)
        trainer.validate(model, dataloaders=loader, verbose=False)
        return dict(model.last_eval, shards=shard_dir)

    results = {"final_epoch": final_epoch, "seed": args.seed, "ckpt": args.ckpt,
               "random_encoder": args.random_encoder, "data_dir": args.data_dir,
               "fit_seconds": round(fit_seconds), "val_history": model.val_history,
               "eval_only_rerun": bool(args.eval_only)}
    test_glob = os.path.join(args.test_data_dir, "test", "*.tar")
    results["test_final"] = evaluate("test_final", test_glob)              # PRIMARY: final decoder epoch
    for spec in args.extra_eval:                                           # transfer, final decoder only
        name, d = spec.split("=", 1)
        results[f"extra_{name}_final"] = evaluate(f"extra_{name}_final", os.path.join(d, "val", "*.tar"))
    model.decoder.load_state_dict(model.best_decoder)                      # SECONDARY: best validation epoch
    results["best_val_epoch"], results["best_val_iou"] = model.best_epoch, model.best_val_iou
    results["test_bestval"] = evaluate("test_bestval", test_glob)

    if rank == 0:
        os.makedirs(os.path.dirname(os.path.abspath(args.results_json)), exist_ok=True)
        with open(args.results_json, "w") as f:
            json.dump(results, f, indent=2)
        print("\n" + "=" * 60)
        print("  UPerNet PROBE COMPLETE")
        print(f"  test IoU final {results['test_final']['iou']:.4f}  best-val epoch {results['best_val_epoch']}"
              f" -> test IoU {results['test_bestval']['iou']:.4f}")
        print("  results: " + args.results_json)
        print("=" * 60)


if __name__ == "__main__":
    main()
