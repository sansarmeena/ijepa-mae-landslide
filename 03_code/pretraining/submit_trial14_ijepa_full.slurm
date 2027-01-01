#!/bin/bash
# Trial 14 I-JEPA -- FULL run. Resumes checkpoints/last.ckpt from the pilot and
# trains until the pre-registered budget of 2,165 GPU-hours (= JEPA-FV 162k).
# Submit ONLY after the pilot passes the checks in README.md, and after setting
# IJEPA_TOTAL_STEPS below from the pilot's measured steps/hour.
#SBATCH --job-name=ijepa14_full
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --nodelist=poddgx03
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=8
#SBATCH --time=UNLIMITED
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/ijepa14_full_%j.out
#SBATCH --error=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/ijepa14_full_%j.err

set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH   # srun is not on PATH when submitted from a non-interactive shell
R=/mnt/projects/digeo/dgx/u0175
TRIAL=$R/trial14_ijepa
cd "$TRIAL"
test -f "$TRIAL/checkpoints/last.ckpt" || { echo "no pilot last.ckpt -- run the pilot first"; exit 1; }

export PYTHONNOUSERSITE=1
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
# poddgx03's local root disk (/tmp) filled up on 2026-10-21: keep temporary files on the project volume
export TMPDIR=$TRIAL/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
export IJEPA_TRIAL_DIR=$TRIAL
# 2026-10-23 (author: "after this run finishes run this on dgx03 for unlimited hours"): from the segment
# after job 281200 on, the run stays on poddgx03 (dgxdigeo, no time limit) with no wall-clock segments.
# It still stops at the 2,165 GPU-h budget. The 23 h shared-dgx version is in the .bak_23h_segments_20261023 copy.
# export IJEPA_WALL_HOURS=23       # segment: checkpoint and stop after 23 h, inside the 24 h limit of shared-dgx
unset IJEPA_WALL_HOURS             # sbatch passes the submitting job's environment on: a 23 h segment would otherwise
                                   # hand IJEPA_WALL_HOURS=23 to its successor (seen in job 292544, 2026-10-24)
# Schedule length: may be revised ONCE, here, from the pilot's measured steps/hour
# (expected total = steps/hour x 2165 / 4 GPUs). The pilot ends at step 20k, inside the
# 40k-step warm-up, where the LR does not depend on this value; EMA momentum and weight
# decay shift by < 0.00002 and < 0.001 at the hand-over. Never change it after this job starts.
# Set 2026-10-23 (author: "submit the full run with IJEPA_TOTAL_STEPS=306000"): the pilot counted
# 143.21 GPU-h for 20,000 steps = 139.65 steps/GPU-h -> 2,165 GPU-h = 302,300 steps; rounded UP,
# because max_steps also caps the run and must not stop it before the gpuh2165 snapshot.
export IJEPA_TOTAL_STEPS=306000

echo "HOST=$(hostname)  JOB=$SLURM_JOB_ID  GPUS=${SLURM_JOB_GPUS:-NA}"
# A crashed segment (lost DataLoader batch -> 15 min timeout, NCCL timeout, ...) resumes from the newest
# verified checkpoint, at most MAX_CRASH_RESTARTS times over the whole run (counter: CRASH_RESTARTS;
# delete it to re-arm). scancel kills this script too, so a cancelled job never resubmits.
MAX_CRASH_RESTARTS=5
set +e
srun --ntasks=4 --ntasks-per-node=4 --cpus-per-task=${SLURM_CPUS_PER_TASK} --kill-on-bad-exit=1      python3 $TRIAL/trial14_ijepa.py --mode full
rc=$?
set -e

if [ -f "$TRIAL/FULL_DONE" ]; then
  echo "full finished: $(cat "$TRIAL/FULL_DONE")"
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
# crash restart (or, with a wall limit, the next segment): same file, so again poddgx03 without a time limit
NEXT=$(sbatch --parsable "$TRIAL/submit_trial14_ijepa_full.slurm")
echo "next segment submitted: $NEXT"
