#!/usr/bin/env python3
"""CPU test of checkpointing and segments in trial14_ijepa.py:
1. a checkpoint write failing with ENOSPC does not stop training and leaves last.ckpt as it was;
2. the next successful write re-links last.ckpt and removes the older checkpoint files;
3. a wall-time stop writes a checkpoint and no done flag; a resume carries the GPU-seconds;
4. the real stop writes a checkpoint and the done flag.
python3 test_trial14_segment.py <trial14_ijepa.py> <workdir>"""
import sys, os, importlib.util, errno, glob
import torch, pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.plugins.io import TorchCheckpointIO

spec = importlib.util.spec_from_file_location("t14", sys.argv[1]); ij = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ij)
work = sys.argv[2]; os.makedirs(work, exist_ok=True)
ckpt_dir, snap_dir, done = os.path.join(work, "ck"), os.path.join(work, "snap"), os.path.join(work, "PILOT_DONE")
os.makedirs(ckpt_dir, exist_ok=True)
ij.SNAPSHOT_EVERY, ij.SAMPLE_MATCH_STEP, ij.GPU_HOUR_MILESTONES, ij.GPU_HOUR_BUDGET = 10**9, 10**9, (), 1e9
ij.CKPT_EVERY, ij.CKPT_RETRY_WAIT_S = 4, 0
ok = lambda c, m: print(("PASS " if c else "FAIL ") + m) or c
res = []

# fail every write of the step-8 checkpoint (all retries), succeed otherwise
real_save = TorchCheckpointIO.save_checkpoint
def flaky(self, checkpoint, path, storage_options=None):
    if "state_step000008" in str(path):
        with open(path, "wb") as f:
            f.write(b"partial")                       # a partial file, as a full volume leaves behind
        raise OSError(errno.ENOSPC, "No space left on device")
    return real_save(self, checkpoint, path, storage_options)
TorchCheckpointIO.save_checkpoint = flaky

class Synth(torch.utils.data.IterableDataset):
    def __iter__(self):
        g = torch.Generator().manual_seed(1)
        while True:
            yield (torch.rand(2, 3, 128, 128, generator=g),)

def make(wall, max_steps):
    m = ij.ChronoIJEPA(dim=64, depth=2, heads=4, img_size=128, patch_size=16, pred_dim=32, pred_depth=2,
                       pred_heads=4, warmup_steps=4, total_steps=40, grad_checkpoint=False)
    cb = ij.BudgetAndSnapshots(snap_dir, max_steps=max_steps, wall_hours=wall, ckpt_dir=ckpt_dir, done_flag=done)
    tr = pl.Trainer(accelerator="cpu", devices=1, max_steps=40, max_epochs=-1, limit_train_batches=1000,
                    accumulate_grad_batches=2, precision="32-true", callbacks=[cb], plugins=[ij.SafeCheckpointIO()],
                    logger=CSVLogger(work, name="logs"), enable_checkpointing=False,
                    enable_progress_bar=False, enable_model_summary=False)
    return m, cb, tr

dl = torch.utils.data.DataLoader(Synth(), batch_size=None)
last = os.path.join(ckpt_dir, "last.ckpt")

# run 1: checkpoints at 4 (ok), 8 (fails), 12 (ok); real stop at 14
m, cb, tr = make(wall=None, max_steps=14)
saved = {}
orig_full = cb._full_save
def spy(trainer, step, why):
    orig_full(trainer, step, why)
    saved[step] = os.path.realpath(last) if os.path.lexists(last) else None
cb._full_save = spy
tr.fit(m, train_dataloaders=dl)
res.append(ok(tr.global_step == 14, f"training continued past the failed step-8 save (stopped at {tr.global_step})"))
res.append(ok(saved.get(8) == saved.get(4) and saved.get(4) and saved[4].endswith("state_step000004.ckpt"),
              "after the failed save, last.ckpt still points to the step-4 checkpoint"))
res.append(ok(not os.path.exists(os.path.join(ckpt_dir, "state_step000008.ckpt")), "partial step-8 file removed"))
res.append(ok(saved.get(12, "").endswith("state_step000012.ckpt"), "step-12 save re-linked last.ckpt"))
files = sorted(os.path.basename(p) for p in glob.glob(os.path.join(ckpt_dir, "*.ckpt")))
res.append(ok(files == ["last.ckpt", "state_step000014.ckpt"] and os.path.islink(last),
              f"after the real stop only last.ckpt -> step 14 remains: {files}"))
res.append(ok(os.path.exists(done), "done flag written at the real stop"))
os.remove(done)

# run 2: resume from last.ckpt (step 14), wall stop fires at the first check -> checkpoint, no done flag
m2, cb2, tr2 = make(wall=1e-7, max_steps=30)
gs1 = cb.gpu_seconds
resumed_file = os.path.realpath(last); mtime0 = os.path.getmtime(resumed_file)
tr2.fit(m2, train_dataloaders=dl, ckpt_path=last)
res.append(ok(os.path.getmtime(resumed_file) == mtime0, "the resumed checkpoint was not rewritten after the resume"))
res.append(ok(tr2.global_step >= 14 and not os.path.exists(done), f"segment stop at step {tr2.global_step}, no done flag"))
res.append(ok(os.path.realpath(last).endswith(f"state_step{tr2.global_step:06d}.ckpt"), "segment-end checkpoint linked as last.ckpt"))
res.append(ok(cb2.gpu_seconds >= gs1, f"GPU-seconds carried across the resume ({gs1:.2f} -> {cb2.gpu_seconds:.2f})"))

# run 3: resume again, real stop at 30
m3, cb3, tr3 = make(wall=None, max_steps=30)
tr3.fit(m3, train_dataloaders=dl, ckpt_path=last)
res.append(ok(tr3.global_step == 30 and os.path.exists(done), f"resumed to the real target (step {tr3.global_step}) with done flag"))
print("ALL PASS" if all(res) else "SOME CHECKS FAILED")
