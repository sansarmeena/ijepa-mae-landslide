#!/usr/bin/env python3
# -*- coding: ascii -*-
"""
ChronoSat I-JEPA on the v4.0 lossless shards (Trial 14).

A faithful I-JEPA (Assran et al. 2023, CVPR; official code facebookresearch/ijepa)
trained on exactly the corpus and encoder used for MAE eff226k and JEPA-FV 162k,
so the three encoders can be compared under probe protocol A.

What is deliberately IDENTICAL to Trial 13B (JEPA-FV, trial13b_jepa_v4.py):
  - encoder class, size and parameter names (ChronoSatEncoder: dim 1280, depth 48,
    16 heads, patch 16, 512 px, 867,557,120 parameters; no attention output
    projection, as in MAE and JEPA-FV) -> the existing probe code loads `student.*`
  - corpus (2,033 shards, 4,848,151 patches), loader, decode("torchrgb"), no extra
    input normalisation
  - 576 patches per optimiser step (24 per GPU x GPUs x accumulation)
  - peak LR 3e-4 (= the I-JEPA ViT-H recipe 1e-3 at batch 2048, scaled to 576),
    AdamW betas (0.9, 0.95), bf16-mixed, gradient checkpointing

What is CHANGED to follow I-JEPA (the JEPA-FV defects):
  - teacher sees the SAME image (no left-right flip)
  - student encodes ONLY the visible context tokens (no zero-filled pixels)
  - 4 target blocks per image (scale 0.15-0.2, aspect 0.75-1.5) and one context
    block (scale 0.85-1.0) with the target tokens removed
  - narrow transformer predictor (384-d, depth 12) that receives the target
    POSITIONS as mask tokens and predicts the teacher features at those positions
  - loss = smooth L1 between predictions and layer-normed teacher features of the
    target tokens only (official code); no variance hinge
  - EMA momentum linear 0.996 -> 1.0; weight decay cosine 0.04 -> 0.4 (official)

Evaluation safeguards built in (pre-registered, not chosen after the fact):
  - weights-only snapshots every SNAPSHOT_EVERY optimiser steps
  - a snapshot at step 162,000 (93,312,000 samples = JEPA-FV 162k, sample-matched)
  - snapshots when cumulative GPU-hours cross 1,935 (MAE eff226k) and 2,165
    (JEPA-FV 162k), and training STOPS at GPU_HOUR_BUDGET
  - the evaluated checkpoint is the budget-matched snapshot, decided now

Usage (on the DGX, through the Slurm script):
  python3 trial14_ijepa.py --mode pilot   # stops at PILOT_MAX_STEPS, resumable
  python3 trial14_ijepa.py --mode full    # resumes last.ckpt, runs to the budget
"""
import os, sys, math, time, argparse, glob, zipfile
from datetime import timedelta
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl
import webdataset as wds
from torch.utils.data import DataLoader
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor, Callback
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512")
torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True

# A DataLoader worker hands each batch to the main process through a /dev/shm file that it creates and
# unlinks at once. On poddgx03 that file sometimes disappears before the unlink (2026-10-21 13:26, job
# 242481; probe task 7 twice): the worker's queue thread drops the batch and the main process waits for
# it forever. The original storage is untouched by the failed call, so the share is simply retried with
# a new file. Workers are forked, so they inherit this patch.
_ORIG_SHARE_FD = torch.UntypedStorage._share_fd_cpu_
SHM_RETRIES = 5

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

# ----------------------------------------------------------------------------- config
ROOT       = "/mnt/projects/digeo/dgx/u0175"
TRIAL_DIR  = os.environ.get("IJEPA_TRIAL_DIR", ROOT + "/trial14_ijepa")
SHARD_DIR  = ROOT + "/chronosat_training_trial12/trial12_lossless_shards"
N_SHARDS_EXPECTED = 2033

GLOBAL_BATCH   = 576                 # patches per optimiser step (same as JEPA-FV and MAE M4-M5)
BATCH_PER_GPU  = 24
TOTAL_OPT_STEPS = int(os.environ.get("IJEPA_TOTAL_STEPS", 280000))  # schedule length; set from pilot throughput
WARMUP_STEPS   = 40000               # ~ JEPA-FV's 41,665
MAX_LR, START_LR, FINAL_LR = 3e-4, 1e-6, 1e-6
WD_START, WD_END = 0.04, 0.4
EMA_START, EMA_END = 0.996, 1.0
GRAD_CLIP      = 1.0                 # official I-JEPA has none; kept as a guard against a 3-week divergence
STEPS_PER_EPOCH = 5000               # nominal epoch = 5,000 optimiser steps (bookkeeping only, sampling is with replacement)

PILOT_MAX_STEPS = int(os.environ.get("IJEPA_PILOT_STEPS", 20000))   # = the first 20k snapshot, used for the pilot probe
CKPT_EVERY      = 2000               # full-state checkpoint (~14 GB) every 2,000 optimiser steps (~3.6 h)
LOADER_TIMEOUT_S = 900               # a batch lost by a worker raises after 15 min instead of hanging DDP
CKPT_RETRIES, CKPT_RETRY_WAIT_S = 3, 600   # a full shared volume: retry, then keep training on the old checkpoint
SNAP_RETRY_STEPS = 500               # a failed weights-only snapshot is retried this many steps later
SNAPSHOT_EVERY  = 20000
SAMPLE_MATCH_STEP = 162000           # 162,000 x 576 = 93,312,000 samples = JEPA-FV 162k
GPU_HOUR_MILESTONES = (1935.0, 2165.0)   # MAE eff226k, JEPA-FV 162k (H100 GPU-hours, allocated x wall)
GPU_HOUR_BUDGET     = 2165.0

# masking (official I-JEPA defaults)
N_TARGETS      = 4
TGT_SCALE      = (0.15, 0.20)
TGT_ASPECT     = (0.75, 1.50)
CTX_SCALE      = (0.85, 1.00)
MIN_KEEP       = 10

PRED_DIM, PRED_DEPTH, PRED_HEADS = 384, 12, 12


# ----------------------------------------------------------------------------- encoder (identical to Trial 13B)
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
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = F.scaled_dot_product_attention(q, k, v)
        x = x + attn.transpose(1, 2).reshape(B, N, C)
        x = x + self.mlp(self.norm2(x))
        return x


class ChronoSatHybridBlock(nn.Module):
    """Spatial-only, as in Trial 13B (keeps the `blocks.i.spatial.*` parameter names)."""
    def __init__(self, dim, heads):
        super().__init__()
        self.spatial = SpatialFlashBlock(dim, heads)
    def forward(self, x, T=1):
        return self.spatial(x)


class ChronoSatEncoder(nn.Module):
    def __init__(self, dim=1280, patch_size=16, img_size=512, depth=48, heads=16,
                 use_grad_checkpoint=True):
        super().__init__()
        self.patch = nn.Conv2d(3, dim, patch_size, patch_size)
        num_patches = (img_size // patch_size) ** 2
        self.pos = nn.Parameter(torch.randn(1, num_patches, dim) * 0.02)
        self.blocks = nn.ModuleList([ChronoSatHybridBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.use_grad_checkpoint = use_grad_checkpoint

    def forward(self, x, keep_idx=None, T=1):
        """keep_idx: (B, K) token indices to encode; None = all tokens (teacher, probes)."""
        from torch.utils.checkpoint import checkpoint as grad_checkpoint
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos
        if keep_idx is not None:
            x = gather_tokens(x, keep_idx)
        for blk in self.blocks:
            if self.use_grad_checkpoint and self.training:
                x = grad_checkpoint(blk, x, T, use_reentrant=False)
            else:
                x = blk(x, T)
        return self.norm(x)


def gather_tokens(x, idx):
    """x (B, N, C), idx (B, K) -> (B, K, C)."""
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


# ----------------------------------------------------------------------------- predictor (I-JEPA style)
def sincos_2d(dim, grid):
    """Fixed 2-D sin-cos position embedding, (grid*grid, dim), as in the I-JEPA predictor."""
    assert dim % 4 == 0
    gy, gx = torch.meshgrid(torch.arange(grid, dtype=torch.float32),
                            torch.arange(grid, dtype=torch.float32), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(dim // 4, dtype=torch.float32) / (dim / 4)))
    out = []
    for g in (gy, gx):
        a = g.flatten()[:, None] * omega[None, :]
        out += [torch.sin(a), torch.cos(a)]
    return torch.cat(out, dim=1)


class PredBlock(nn.Module):
    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Linear(int(dim * mlp_ratio), dim))
        self.heads = heads
    def forward(self, x):
        B, N, C = x.shape
        qkv = (self.qkv(self.norm1(x)).reshape(B, N, 3, self.heads, C // self.heads)
               .permute(2, 0, 3, 1, 4))
        a = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.proj(a.transpose(1, 2).reshape(B, N, C))
        return x + self.mlp(self.norm2(x))


class IJEPAPredictor(nn.Module):
    def __init__(self, enc_dim, grid, dim=PRED_DIM, depth=PRED_DEPTH, heads=PRED_HEADS):
        super().__init__()
        self.embed = nn.Linear(enc_dim, dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.register_buffer("pos", sincos_2d(dim, grid)[None], persistent=False)
        self.blocks = nn.ModuleList([PredBlock(dim, heads) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, enc_dim)
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, ctx, ctx_idx, tgt_idx):
        """ctx (B, K, enc_dim) context features at ctx_idx (B, K);
        tgt_idx (M, B, T) target positions -> predictions (M*B, T, enc_dim)."""
        M, B, T = tgt_idx.shape
        pos = self.pos.expand(B, -1, -1)
        x = self.embed(ctx) + gather_tokens(pos, ctx_idx)                 # (B, K, D)
        x = x.repeat(M, 1, 1)                                             # (M*B, K, D), mask-major
        t_idx = tgt_idx.reshape(M * B, T)
        m = self.mask_token + gather_tokens(pos.repeat(M, 1, 1), t_idx)  # (M*B, T, D)
        z = torch.cat([x, m], dim=1)
        for blk in self.blocks:
            z = blk(z)
        return self.out(self.norm(z[:, -T:]))


# ----------------------------------------------------------------------------- multi-block masks
def _block_size(scale, aspect, grid, gen):
    s = scale[0] + torch.rand(1, generator=gen).item() * (scale[1] - scale[0])
    a = aspect[0] + torch.rand(1, generator=gen).item() * (aspect[1] - aspect[0])
    n = s * grid * grid
    h = int(round(math.sqrt(n * a)))
    w = int(round(math.sqrt(n / a)))
    return max(1, min(h, grid - 1)), max(1, min(w, grid - 1))


def sample_masks(B, grid, gen=None):
    """Official I-JEPA collator logic: one block size per batch, positions per sample,
    context = context block minus the union of the target blocks, every index list
    truncated to the batch minimum so the tensors are rectangular.
    Returns ctx_idx (B, K) and tgt_idx (M, B, T), both long, sorted per row."""
    th, tw = _block_size(TGT_SCALE, TGT_ASPECT, grid, gen)
    ch, cw = _block_size(CTX_SCALE, (1.0, 1.0), grid, gen)
    ctx_rows, tgt_rows = [], [[] for _ in range(N_TARGETS)]
    for _ in range(B):
        for _attempt in range(20):
            union = torch.zeros(grid, grid, dtype=torch.bool)
            tgts = []
            for _m in range(N_TARGETS):
                y = torch.randint(0, grid - th + 1, (1,), generator=gen).item()
                x = torch.randint(0, grid - tw + 1, (1,), generator=gen).item()
                t = torch.zeros(grid, grid, dtype=torch.bool)
                t[y:y + th, x:x + tw] = True
                tgts.append(t); union |= t
            y = torch.randint(0, grid - ch + 1, (1,), generator=gen).item()
            x = torch.randint(0, grid - cw + 1, (1,), generator=gen).item()
            c = torch.zeros(grid, grid, dtype=torch.bool)
            c[y:y + ch, x:x + cw] = True
            c &= ~union
            if int(c.sum()) >= MIN_KEEP:
                break
        ctx_rows.append(torch.nonzero(c.flatten()).squeeze(1))
        for m in range(N_TARGETS):
            tgt_rows[m].append(torch.nonzero(tgts[m].flatten()).squeeze(1))
    k = min(len(r) for r in ctx_rows)
    t = min(len(r) for rows in tgt_rows for r in rows)
    ctx_idx = torch.stack([r[:k] for r in ctx_rows])
    tgt_idx = torch.stack([torch.stack([r[:t] for r in rows]) for rows in tgt_rows])
    return ctx_idx, tgt_idx


# ----------------------------------------------------------------------------- Lightning module
class ChronoIJEPA(pl.LightningModule):
    def __init__(self, dim=1280, depth=48, heads=16, img_size=512, patch_size=16,
                 max_lr=MAX_LR, start_lr=START_LR, final_lr=FINAL_LR,
                 wd_start=WD_START, wd_end=WD_END, ema_start=EMA_START, ema_end=EMA_END,
                 warmup_steps=WARMUP_STEPS, total_steps=TOTAL_OPT_STEPS,
                 pred_dim=PRED_DIM, pred_depth=PRED_DEPTH, pred_heads=PRED_HEADS,
                 grad_checkpoint=True):
        super().__init__()
        self.save_hyperparameters()
        self.grid = img_size // patch_size
        self.student = ChronoSatEncoder(dim, patch_size, img_size, depth, heads, grad_checkpoint)
        self.teacher = ChronoSatEncoder(dim, patch_size, img_size, depth, heads, False)
        self.teacher.load_state_dict(self.student.state_dict())
        for p in self.teacher.parameters():
            p.requires_grad = False
        self.predictor = IJEPAPredictor(dim, self.grid, pred_dim, pred_depth, pred_heads)

    # schedules, all functions of the optimiser step
    def ema_momentum(self, step):
        return self.hparams.ema_start + (self.hparams.ema_end - self.hparams.ema_start) * min(1.0, step / self.hparams.total_steps)

    def weight_decay_at(self, step):
        p = min(1.0, step / self.hparams.total_steps)
        return self.hparams.wd_end + 0.5 * (self.hparams.wd_start - self.hparams.wd_end) * (1 + math.cos(math.pi * p))

    def on_before_zero_grad(self, optimizer):
        m = self.ema_momentum(self.global_step)
        with torch.no_grad():
            for s, t in zip(self.student.parameters(), self.teacher.parameters()):
                t.data.mul_(m).add_(s.data, alpha=1 - m)

    def on_before_optimizer_step(self, optimizer):
        wd = self.weight_decay_at(self.global_step)
        for g in optimizer.param_groups:
            if g.get("is_decay", False):
                g["weight_decay"] = wd

    def training_step(self, batch, batch_idx):
        imgs = batch[0] if isinstance(batch, (list, tuple)) else batch
        B = imgs.shape[0]
        ctx_idx, tgt_idx = sample_masks(B, self.grid)
        ctx_idx, tgt_idx = ctx_idx.to(self.device), tgt_idx.to(self.device)
        M, _, T = tgt_idx.shape

        with torch.no_grad():
            h = self.teacher(imgs)                                       # (B, N, C), same view
            h = F.layer_norm(h, (h.size(-1),))
            h_t = torch.cat([gather_tokens(h, tgt_idx[m]) for m in range(M)], 0)  # (M*B, T, C)

        z_ctx = self.student(imgs, keep_idx=ctx_idx)                     # context tokens only
        z = self.predictor(z_ctx, ctx_idx, tgt_idx)                       # (M*B, T, C)
        loss = F.smooth_l1_loss(z.float(), h_t.float())

        with torch.no_grad():                                             # collapse monitors
            tgt_std = h_t.float().flatten(0, 1).std(0).mean()
            pred_std = z.float().flatten(0, 1).std(0).mean()
        n_tok = self.grid * self.grid
        self.log("ijepa_loss", loss, prog_bar=True, sync_dist=True, batch_size=B)
        self.log("tgt_std", tgt_std, sync_dist=True, batch_size=B)
        self.log("pred_std", pred_std, sync_dist=True, batch_size=B)
        self.log("ctx_frac", ctx_idx.shape[1] / n_tok, sync_dist=True, batch_size=B)
        self.log("tgt_frac", T / n_tok, sync_dist=True, batch_size=B)
        if self.global_step % 100 == 0:
            self.log("ema_momentum", self.ema_momentum(self.global_step), sync_dist=True, batch_size=B)
            self.log("weight_decay", self.weight_decay_at(self.global_step), sync_dist=True, batch_size=B)
        return loss

    def configure_optimizers(self):
        decay, nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            (nodecay if (p.ndim <= 1 or "pos" in name or "mask_token" in name) else decay).append(p)
        opt = torch.optim.AdamW([
            {"params": decay, "weight_decay": self.hparams.wd_start, "is_decay": True},
            {"params": nodecay, "weight_decay": 0.0, "is_decay": False},
        ], lr=self.hparams.max_lr, betas=(0.9, 0.95))
        hp = self.hparams
        def lr_lambda(step):
            if step < hp.warmup_steps:
                return (hp.start_lr + (hp.max_lr - hp.start_lr) * step / hp.warmup_steps) / hp.max_lr
            p = min(1.0, (step - hp.warmup_steps) / max(1, hp.total_steps - hp.warmup_steps))
            return (hp.final_lr + 0.5 * (hp.max_lr - hp.final_lr) * (1 + math.cos(math.pi * p))) / hp.max_lr
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
        return {"optimizer": opt, "lr_scheduler": {"scheduler": sched, "interval": "step"}}


# ----------------------------------------------------------------------------- checkpoint IO that survives a full volume
class SafeCheckpointIO(TorchCheckpointIO):
    """2026-10-19/20: rank 0's 14 GB checkpoint write hit ENOSPC on the shared NFS volume twice
    (jobs 237594 and 239290); the exception left ranks 1-3 waiting in a collective until the
    NCCL timeout. Here a failed write is retried, then given up WITHOUT raising, so rank 0
    still reaches the barrier in trainer.save_checkpoint and training continues."""
    def __init__(self):
        super().__init__()
        self.last_ok = None

    def save_checkpoint(self, checkpoint, path, storage_options=None):
        for attempt in range(1, CKPT_RETRIES + 1):
            try:
                super().save_checkpoint(checkpoint, path, storage_options)
                self.last_ok = True
                return
            except OSError as e:
                print(f"[CKPT WRITE FAILED] attempt {attempt}/{CKPT_RETRIES}: {path}: {e}", flush=True)
                try:
                    os.remove(path)
                except OSError:
                    pass
                if attempt < CKPT_RETRIES:
                    time.sleep(CKPT_RETRY_WAIT_S)
        self.last_ok = False


# ----------------------------------------------------------------------------- pre-registered snapshots + budget
class BudgetAndSnapshots(Callback):
    """Tracks cumulative GPU-hours (allocated GPUs x wall time) across resumes, writes
    weights-only snapshots at fixed steps and GPU-hour milestones, and stops at the budget.
    Decisions are taken on rank 0 and broadcast, so every rank stops together."""
    def __init__(self, snap_dir, max_steps=None, final_tag=None, wall_hours=None, ckpt_dir=None, done_flag=None):
        self.snap_dir = snap_dir
        self.max_steps = max_steps
        self.final_tag = final_tag   # full run: also snapshot the last step, in case the schedule ends before the budget
        self.wall_hours = wall_hours # segment length: save a full checkpoint and stop before the Slurm time limit
        self.ckpt_dir = ckpt_dir
        self.done_flag = done_flag   # written when training ends for a real reason (budget, pilot steps, schedule)
        self._wall_stop = False
        self.gpu_seconds = 0.0
        self.done = []          # milestone tags already written
        self._t = None
        self._last_step = None
        self._snap_retry = {}     # tag -> earliest step for the next attempt after a failed write

    def state_dict(self):
        return {"gpu_seconds": self.gpu_seconds, "done": list(self.done)}

    def load_state_dict(self, sd):
        self.gpu_seconds = float(sd.get("gpu_seconds", 0.0))
        self.done = list(sd.get("done", []))

    def on_train_start(self, trainer, pl_module):
        self._t = self._segment_start = time.time()
        self._saved_step = trainer.global_step     # the resumed state is already on disk: never re-save it
        os.makedirs(self.snap_dir, exist_ok=True)

    def _snapshot(self, trainer, pl_module, tag):
        """Weights-only snapshot, rank 0 only (no collective). A failed write is retried
        SNAP_RETRY_STEPS later; the tag is marked done only after a successful write."""
        if tag in self.done or trainer.global_step < self._snap_retry.get(tag, -1):
            return
        if not trainer.is_global_zero:
            self.done.append(tag)
            return
        path = os.path.join(self.snap_dir, f"ijepa_{tag}_step{trainer.global_step:06d}.pt")
        try:
            torch.save({"student": pl_module.student.state_dict(),
                        "teacher": pl_module.teacher.state_dict(),
                        "global_step": trainer.global_step,
                        "samples": trainer.global_step * GLOBAL_BATCH,
                        "gpu_hours": self.gpu_seconds / 3600.0,
                        "hparams": dict(pl_module.hparams)}, path)
        except OSError as e:
            print(f"[SNAPSHOT FAILED] {tag}: {path}: {e}; retry after {SNAP_RETRY_STEPS} steps", flush=True)
            try:
                os.remove(path)
            except OSError:
                pass
            self._snap_retry[tag] = trainer.global_step + SNAP_RETRY_STEPS
            return
        self.done.append(tag)
        print(f"[SNAPSHOT] {tag}: {path} ({self.gpu_seconds / 3600.0:.1f} GPU-h)", flush=True)

    def _full_save(self, trainer, step, why):
        """Full-state checkpoint: new file first, verified, then last.ckpt is re-linked and the
        older checkpoints are removed. A failed save leaves the previous last.ckpt untouched."""
        if step == getattr(self, "_saved_step", None):
            return                                 # this step is already the checkpoint on disk
        path = os.path.join(self.ckpt_dir, f"state_step{step:06d}.ckpt")
        tmp_path = path + ".partial"               # never write over a file last.ckpt may point to
        trainer.save_checkpoint(tmp_path)          # every rank calls; rank 0 writes; barrier inside
        self._saved_step = step
        if not trainer.is_global_zero:
            return
        ok = getattr(trainer.strategy.checkpoint_io, "last_ok", True) and os.path.exists(tmp_path) \
            and zipfile.is_zipfile(tmp_path)
        if not ok:
            print(f"[CKPT] {why} save at step {step} FAILED; last.ckpt unchanged", flush=True)
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            self._saved_step = None
            return
        os.replace(tmp_path, path)
        tmp = os.path.join(self.ckpt_dir, ".last.tmp")
        if os.path.lexists(tmp):
            os.remove(tmp)
        os.symlink(os.path.basename(path), tmp)
        os.replace(tmp, os.path.join(self.ckpt_dir, "last.ckpt"))
        for old in glob.glob(os.path.join(self.ckpt_dir, "*.ckpt")) + glob.glob(os.path.join(self.ckpt_dir, "*.partial")):
            if os.path.basename(old) not in ("last.ckpt", os.path.basename(path)):
                os.remove(old)
        print(f"[CKPT] {why}: step {step} -> {path}", flush=True)

    def on_train_end(self, trainer, pl_module):
        if self._wall_stop:
            return                       # segment boundary, not the end of training
        if self.final_tag:
            self._snapshot(trainer, pl_module, self.final_tag)
        if self.done_flag and trainer.is_global_zero:
            with open(self.done_flag, "w") as f:
                f.write(f"step {trainer.global_step}  gpu_hours {self.gpu_seconds / 3600.0:.2f}\n")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        now = time.time()
        self.gpu_seconds += (now - self._t) * trainer.world_size
        self._t = now
        step = trainer.global_step
        if step == self._last_step:
            return                                                    # act once per optimiser step
        self._last_step = step
        tags = []
        if step > 0 and step % SNAPSHOT_EVERY == 0:
            tags.append(f"every{SNAPSHOT_EVERY // 1000}k_{step // 1000}k")
        if step >= SAMPLE_MATCH_STEP:
            tags.append("samplematch_jepafv162k")
        gh = self.gpu_seconds / 3600.0
        for g in GPU_HOUR_MILESTONES:
            if gh >= g:
                tags.append(f"gpuh{int(g)}")
        # identical decision on every rank
        tags = trainer.strategy.broadcast(tags, src=0)
        for tag in tags:
            self._snapshot(trainer, pl_module, tag)
        stop = gh >= GPU_HOUR_BUDGET or (self.max_steps is not None and step >= self.max_steps)
        stop = trainer.strategy.broadcast(stop, src=0)
        # segment boundary: full-state checkpoint, then stop; the Slurm script submits the next segment
        wall = self.wall_hours is not None and (time.time() - self._segment_start) >= self.wall_hours * 3600
        wall = trainer.strategy.broadcast(wall, src=0) and not stop
        periodic = step > 0 and step % CKPT_EVERY == 0
        if (periodic or stop or wall) and self.ckpt_dir and not trainer.should_stop:
            self._full_save(trainer, step, "real stop" if stop else ("segment end" if wall else "periodic"))
        if stop and not trainer.should_stop:
            if trainer.is_global_zero:
                print(f"[STOP] step {step}, {gh:.1f} GPU-h", flush=True)
            trainer.should_stop = True
        elif wall and not trainer.should_stop:
            if trainer.is_global_zero:
                print(f"[SEGMENT END] step {step}, {gh:.1f} GPU-h", flush=True)
            self._wall_stop = True
            trainer.should_stop = True


# ----------------------------------------------------------------------------- data
def get_dataloader(data_dir, batch_size, steps_per_epoch):
    shards = sorted(os.path.join(data_dir, s) for s in os.listdir(data_dir) if s.endswith(".tar"))
    if int(os.environ.get("LOCAL_RANK", 0)) == 0:
        print(f"[DATA] {len(shards)} shards from {data_dir}", flush=True)
    if len(shards) != N_SHARDS_EXPECTED:
        raise SystemExit(f"expected {N_SHARDS_EXPECTED} shards, found {len(shards)}")
    dataset = (
        wds.WebDataset(shards, resampled=True, shardshuffle=True, nodesplitter=wds.split_by_node)
        .shuffle(10000)
        .decode("torchrgb")
        .to_tuple("png")
        .batched(batch_size, partial=False)
        .with_epoch(steps_per_epoch)
    )
    return DataLoader(dataset, batch_size=None, num_workers=16, timeout=LOADER_TIMEOUT_S,
                      pin_memory=True, persistent_workers=True, prefetch_factor=4)


# ----------------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["pilot", "full"], required=True)
    args = ap.parse_args()

    num_gpus = int(os.environ.get("SLURM_NTASKS", torch.cuda.device_count()))
    if GLOBAL_BATCH % (BATCH_PER_GPU * num_gpus):
        raise SystemExit(f"{GLOBAL_BATCH} patches/step is not divisible by {BATCH_PER_GPU} x {num_gpus} GPUs")
    grad_accum = GLOBAL_BATCH // (BATCH_PER_GPU * num_gpus)
    micro_per_epoch = STEPS_PER_EPOCH * grad_accum
    max_steps = PILOT_MAX_STEPS if args.mode == "pilot" else None

    ckpt_dir = os.path.join(TRIAL_DIR, "checkpoints")
    snap_dir = os.path.join(TRIAL_DIR, "snapshots")
    os.makedirs(ckpt_dir, exist_ok=True)
    rank0 = int(os.environ.get("LOCAL_RANK", 0)) == 0
    if rank0:
        print("=" * 64)
        print(f"  Trial 14 -- I-JEPA on v4.0 lossless shards   mode={args.mode}")
        print(f"  GPUs {num_gpus} x {BATCH_PER_GPU} x accum {grad_accum} = {GLOBAL_BATCH} patches/step")
        print(f"  schedule {TOTAL_OPT_STEPS} steps, warm-up {WARMUP_STEPS}, LR {MAX_LR}, WD {WD_START}->{WD_END}")
        print(f"  EMA {EMA_START}->{EMA_END}, clip {GRAD_CLIP}, predictor {PRED_DIM}d x {PRED_DEPTH}")
        print(f"  targets {N_TARGETS} x scale {TGT_SCALE}, context scale {CTX_SCALE}")
        print(f"  budget {GPU_HOUR_BUDGET} GPU-h, pilot stop {PILOT_MAX_STEPS if max_steps else '-'}")
        print(f"  shards {SHARD_DIR}\n  trial  {TRIAL_DIR}")
        print("=" * 64, flush=True)

    model = ChronoIJEPA()
    # resume from last.ckpt: a link to the newest verified state_step*.ckpt (or the legacy file at step 2,000)
    last = os.path.join(ckpt_dir, "last.ckpt")
    resume = last if os.path.exists(last) else None
    wall_hours = float(os.environ["IJEPA_WALL_HOURS"]) if os.environ.get("IJEPA_WALL_HOURS") else None
    done_flag = os.path.join(TRIAL_DIR, f"{args.mode.upper()}_DONE")
    if rank0:
        print(f"[RESUME] full state from {resume}" if resume else "[FIRST RUN] fresh init", flush=True)
        print(f"[SEGMENT] wall limit {wall_hours} h" if wall_hours else "[SEGMENT] no wall limit", flush=True)

    trainer = pl.Trainer(
        accelerator="gpu", devices=num_gpus,
        # 3 h collective timeout: on 2026-10-19 a 14 GB checkpoint write on rank 0 stalled on NFS for
        # > 30 min and the default NCCL timeout killed the run (job 237594, step 4,000)
        strategy=DDPStrategy(find_unused_parameters=False, gradient_as_bucket_view=True,
                             timeout=timedelta(hours=3)),
        precision="bf16-mixed", max_steps=TOTAL_OPT_STEPS, max_epochs=-1,
        limit_train_batches=micro_per_epoch, accumulate_grad_batches=grad_accum,
        log_every_n_steps=10, gradient_clip_val=GRAD_CLIP,
        # checkpoints are written by BudgetAndSnapshots._full_save (every CKPT_EVERY steps, at segment
        # ends and at the real stop), not by ModelCheckpoint, whose top-k bookkeeping would delete the
        # previous checkpoint even after a failed write
        enable_checkpointing=False, plugins=[SafeCheckpointIO()],
        callbacks=[
            LearningRateMonitor(logging_interval="step"),
            BudgetAndSnapshots(snap_dir, max_steps=max_steps,
                               final_tag="final" if args.mode == "full" else None,
                               wall_hours=wall_hours, ckpt_dir=ckpt_dir, done_flag=done_flag),
        ],
        logger=CSVLogger(save_dir=TRIAL_DIR, name="logs"),
    )
    trainer.fit(model, train_dataloaders=get_dataloader(SHARD_DIR, BATCH_PER_GPU, micro_per_epoch),
                ckpt_path=resume)
