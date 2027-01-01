#!/usr/bin/env python3
"""CPU smoke test of trial14_ijepa.py with a tiny model. Usage:
python3 test_trial14_tiny.py <trial14_ijepa.py> <trial13b_jepa_v4.py> <workdir>"""
import sys, os, importlib.util, glob, math
import torch

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

new_path, old_path, work = sys.argv[1], sys.argv[2], sys.argv[3]
ij = load(new_path, "trial14")
old = load(old_path, "trial13b")
ok = lambda c, msg: print(("PASS " if c else "FAIL ") + msg) or c
results = []

# 1. full-size encoder is identical to JEPA-FV's (names, shapes, parameter count)
with torch.device("meta"):
    e_new, e_old = ij.ChronoSatEncoder(), old.ChronoSatEncoder()
    pred = ij.IJEPAPredictor(1280, 32)
sd_new = {k: tuple(v.shape) for k, v in e_new.state_dict().items()}
sd_old = {k: tuple(v.shape) for k, v in e_old.state_dict().items()}
n_new = sum(p.numel() for p in e_new.parameters())
results.append(ok(sd_new == sd_old, f"encoder state_dict identical to JEPA-FV ({len(sd_new)} tensors)"))
results.append(ok(n_new == 867_557_120, f"encoder parameters {n_new:,} (expected 867,557,120)"))
print(f"     predictor parameters {sum(p.numel() for p in pred.parameters()):,}")

# 2. masks on the real 32 x 32 grid
torch.manual_seed(0)
overlap = 0; ctx_fr = []; tgt_sz = []
for _ in range(50):
    c, t = ij.sample_masks(24, 32)
    assert c.shape[0] == 24 and t.shape[:2] == (4, 24)
    for b in range(24):
        u = set(t[:, b].flatten().tolist())
        overlap += len(u & set(c[b].tolist()))
    ctx_fr.append(c.shape[1] / 1024); tgt_sz.append(t.shape[2] / 1024)
results.append(ok(overlap == 0, "context never contains a target token"))
print(f"     context fraction {min(ctx_fr):.2f}-{max(ctx_fr):.2f} (mean {sum(ctx_fr)/50:.2f}); "
      f"target block {min(tgt_sz):.3f}-{max(tgt_sz):.3f} of the image")
results.append(ok(0.12 <= min(tgt_sz) and max(tgt_sz) <= 0.23, "target block size within ~0.15-0.20"))

# 3. tiny training run on CPU with accumulation, snapshots and an early stop
import pytorch_lightning as pl
from pytorch_lightning.loggers import CSVLogger
ij.SNAPSHOT_EVERY, ij.SAMPLE_MATCH_STEP = 3, 5
ij.GPU_HOUR_MILESTONES, ij.GPU_HOUR_BUDGET = (1e-9,), 1e9
model = ij.ChronoIJEPA(dim=64, depth=2, heads=4, img_size=128, patch_size=16,
                       pred_dim=32, pred_depth=2, pred_heads=4,
                       warmup_steps=4, total_steps=40, grad_checkpoint=True)
t0 = {k: v.clone() for k, v in model.teacher.state_dict().items()}
class Synth(torch.utils.data.IterableDataset):
    def __iter__(self):
        g = torch.Generator().manual_seed(1)
        while True:
            yield (torch.rand(4, 3, 128, 128, generator=g),)
dl = torch.utils.data.DataLoader(Synth(), batch_size=None)
cb = ij.BudgetAndSnapshots(os.path.join(work, "snap"), max_steps=8, final_tag="final")
tr = pl.Trainer(accelerator="cpu", devices=1, max_steps=40, max_epochs=-1, limit_train_batches=100,
                accumulate_grad_batches=2, precision="32-true", gradient_clip_val=1.0,
                callbacks=[cb], logger=CSVLogger(work, name="logs"), enable_checkpointing=False,
                enable_progress_bar=False, enable_model_summary=False)
tr.fit(model, train_dataloaders=dl)
results.append(ok(tr.global_step == 8, f"stopped at optimiser step {tr.global_step} (expected 8)"))
moved = max((model.teacher.state_dict()[k] - t0[k]).abs().max().item() for k in t0)
diff = max((model.teacher.state_dict()[k] - model.student.state_dict()[k]).abs().max().item() for k in t0)
results.append(ok(moved > 0 and diff > 0, f"teacher updated by EMA (max change {moved:.2e}) and differs from student"))
m8 = model.ema_momentum(8)
results.append(ok(abs(m8 - (0.996 + 0.004 * 8 / 40)) < 1e-12, f"EMA momentum at step 8 = {m8:.6f}"))
opt = tr.optimizers[0]
wd = [g["weight_decay"] for g in opt.param_groups]
results.append(ok(wd[1] == 0.0 and abs(wd[0] - model.weight_decay_at(7)) < 1e-9, f"weight decay groups {wd}"))
lr = opt.param_groups[0]["lr"]
results.append(ok(lr > 2.9e-4, f"LR after warm-up {lr:.3e}"))
snaps = sorted(os.path.basename(p) for p in glob.glob(os.path.join(work, "snap", "*.pt")))
print("     snapshots:", snaps)
results.append(ok(any("every0k_0k_step000003" in s or "step000003" in s for s in snaps)
                  and any("samplematch" in s for s in snaps) and any("gpuh0" in s for s in snaps)
                  and any(s.startswith("ijepa_final_step000008") for s in snaps),
                  "periodic, sample-matched, GPU-hour and final snapshots written"))
logs = glob.glob(os.path.join(work, "logs", "*", "metrics.csv"))
import csv
rows = list(csv.DictReader(open(logs[0])))
losses = [float(r["ijepa_loss"]) for r in rows if r.get("ijepa_loss")]
results.append(ok(len(losses) > 0 and all(math.isfinite(x) for x in losses), f"{len(losses)} finite losses logged"))
sd = cb.state_dict(); cb2 = ij.BudgetAndSnapshots("x"); cb2.load_state_dict(sd)
results.append(ok(cb2.gpu_seconds == cb.gpu_seconds and cb2.done == cb.done, "budget state survives a resume"))
print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
