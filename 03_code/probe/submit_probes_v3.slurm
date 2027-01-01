#!/bin/bash
# Pre-registered probes on benchmark v3 (Section 4). One array task = one encoder x fraction x seed,
# 2 GPUs, protocol A settings. Task id -> (encoder row, fraction, seed) is fixed below.
# Submit with:  sbatch --array=0-71%2 submit_probes_v3.slurm   (4 encoders x 6 fractions x 3 seeds;
# %2 = at most 2 tasks, i.e. 4 GPUs, at a time, leaving GPUs for the I-JEPA run and other users)
#SBATCH --job-name=probe_v3
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx         # poddgx05 only: never more than 4 of our GPUs on poddgx03 (author, 2026-10-24)
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/probe_v3_%A_%a.out
#SBATCH --error=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/probe_v3_%A_%a.err

set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
export PYTHONNOUSERSITE=1
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=8
# 2026-10-21: poddgx03's local root disk (/tmp) is 100 % full (not our files); DataLoader workers then
# fail with ENOSPC on /tmp/pymp-*. Keep every temporary file on the project volume instead.
export TMPDIR=$T/tmp/${SLURM_JOB_ID}
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

FRACS=(p01 p05 p10 p25 p50 p100)
TABLE=${PROBE_TABLE:-$T/probe_runs_v3.tsv}
i=$SLURM_ARRAY_TASK_ID
SEED=$(( i % 3 ))
FRAC=${FRACS[$(( (i / 3) % 6 ))]}
ROW=$(( i / 18 + 2 ))                 # +2: header line, 1-based
read -r ENC CKPT ISRAND ROLE < <(sed -n "${ROW}p" "$TABLE" | tr '\t' ' ')   # not RANDOM: a bash builtin
[ -n "$ENC" ] || { echo "no encoder row for task $i"; exit 1; }

# PROBE_RESULTS_ROOT / PROBE_OUTPUTS_ROOT: only for runs outside the pre-registered set (e.g. the pilot
# sanity probe), so analyse_v3.py, which reads every folder under probe_results_v3/, never sees them
RES=${PROBE_RESULTS_ROOT:-$T/probe_results_v3}/$ENC/${FRAC}_s${SEED}.json
OUT=${PROBE_OUTPUTS_ROOT:-$T/probe_outputs_v3}/$ENC/${FRAC}_s${SEED}
# Rendezvous port from the job id (unique per array task), not the array index: on 2026-10-28 two arrays
# with the same index on one node collided on 29500 + i (EADDRINUSE; 319054_1, 319371_2). 20000-29999 sits
# below the ephemeral range (32768+); a port already listening is skipped. Affects start-up only.
PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
while python3 -c "import socket,sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)) != 0)"; do
  PORT=$(( PORT + 1 ))
done
echo "HOST=$(hostname) JOB=${SLURM_ARRAY_JOB_ID}_${i} ENC=$ENC ($ROLE) FRAC=$FRAC SEED=$SEED PORT=$PORT START=$(date -Is)"
[ -f "$RES" ] && { echo "result exists, skipping: $RES"; exit 0; }

EXTRA=()
[ "$ISRAND" = "1" ] && EXTRA+=(--random_encoder)
# training already finished in an earlier attempt (its test evaluation failed): evaluate only
if ls "$OUT"/*/fit_state.json >/dev/null 2>&1; then EXTRA+=(--eval_only); echo "EVAL ONLY: $(ls "$OUT"/*/fit_state.json)"; fi

python3 -m torch.distributed.run --nproc_per_node=2 --master_port=$PORT \
  $T/probe_v3.py \
  --ckpt "$CKPT" --mode frozen_decoder \
  --data_dir $T/probe_data_v3/$FRAC --test_data_dir $T/probe_data_v3/test_split \
  --out_dir "$OUT" --results_json "$RES" \
  --epochs 20 --batch_size 16 --gpus 2 --steps_per_epoch 500 --encoder_depth 48 \
  --seed $SEED --ablation_name "${ENC}_${FRAC}_s${SEED}" "${EXTRA[@]}"
echo "END=$(date -Is)"
