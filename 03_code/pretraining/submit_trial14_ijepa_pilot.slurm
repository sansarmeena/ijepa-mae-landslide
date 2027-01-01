#!/bin/bash
# Trial 14 I-JEPA -- PILOT (first 20,000 optimiser steps on 4 H100, no Slurm time limit).
# The pilot is the first segment of the real run: if it is healthy, the full job
# resumes from checkpoints/last.ckpt with the same schedule.
#SBATCH --job-name=ijepa14_pilot
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo,shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/ijepa14_pilot_%j.out
#SBATCH --error=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/ijepa14_pilot_%j.err

set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH   # srun is not on PATH when submitted from a non-interactive shell
R=/mnt/projects/digeo/dgx/u0175
TRIAL=$R/trial14_ijepa
cd "$TRIAL"

# Environment: the user's own site-packages (torch 2.8.0+cu128, lightning 2.6.0,
# webdataset 1.0.2). NOT pytorch_env/load_env.sh: that points at u0035/sansar_geo,
# which is no longer readable by u0175.
export PYTHONNOUSERSITE=1
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# poddgx03's local root disk (/tmp) filled up on 2026-10-21: keep temporary files on the project volume
export TMPDIR=$TRIAL/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export IJEPA_TRIAL_DIR=$TRIAL
export IJEPA_WALL_HOURS=23         # segment: checkpoint and stop after 23 h, inside the 24 h limit of shared-dgx
export IJEPA_TOTAL_STEPS=280000      # schedule length; revise from the pilot's steps/hour BEFORE the full run
export IJEPA_PILOT_STEPS=20000

echo "HOST=$(hostname)  JOB=$SLURM_JOB_ID  GPUS=${SLURM_JOB_GPUS:-NA}"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
python3 - <<'PY'
import torch, pytorch_lightning as pl, webdataset as wds, os
print("torch", torch.__version__, "| lightning", pl.__version__, "| webdataset", wds.__version__,
      "| GPUs", torch.cuda.device_count())
d = "/mnt/projects/digeo/dgx/u0175/chronosat_training_trial12/trial12_lossless_shards"
n = sum(f.endswith(".tar") for f in os.listdir(d))
print("shards", n)
assert n == 2033, "shard count changed"
PY

# A crashed segment (lost DataLoader batch -> 15 min timeout, NCCL timeout, ...) resumes from the newest
# verified checkpoint, at most MAX_CRASH_RESTARTS times over the whole run (counter: CRASH_RESTARTS;
# delete it to re-arm). scancel kills this script too, so a cancelled job never resubmits.
MAX_CRASH_RESTARTS=5
set +e
srun --ntasks=4 --ntasks-per-node=4 --cpus-per-task=${SLURM_CPUS_PER_TASK} --kill-on-bad-exit=1      python3 $TRIAL/trial14_ijepa.py --mode pilot
rc=$?
set -e

if [ -f "$TRIAL/PILOT_DONE" ]; then
  echo "pilot finished: $(cat "$TRIAL/PILOT_DONE")"
  exit 0
fi
if [ $rc -ne 0 ]; then
  n=$(( $(cat "$TRIAL/CRASH_RESTARTS" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$TRIAL/CRASH_RESTARTS"
  echo "$(date +%FT%T) job $SLURM_JOB_ID exit $rc -> crash restart $n/$MAX_CRASH_RESTARTS" >> "$TRIAL/run_logs/crash_restarts.log"
  if [ $n -gt $MAX_CRASH_RESTARTS ]; then
    echo "segment crashed (exit $rc); $MAX_CRASH_RESTARTS crash restarts used up: not resubmitting"
    exit $rc
  fi
  echo "segment crashed (exit $rc): crash restart $n/$MAX_CRASH_RESTARTS"
fi
# next segment, on any node
NEXT=$(sbatch --parsable "$TRIAL/submit_trial14_ijepa_pilot.slurm")
echo "next segment submitted: $NEXT"
