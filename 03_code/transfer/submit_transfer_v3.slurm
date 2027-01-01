#!/bin/bash
#SBATCH --job-name=transfer_v3
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/transfer_v3_%A_%a.out
# Section 6 item 6 (transfer): counts of the saved final p100 decoders via eval_transfer_v3.py, which wraps
# eval_perpatch_v3.py (unchanged). One array task = one encoder. Copied from submit_perpatch_v3.slurm (cd5ce9f0).
# ENCODERS / DATASETS / OUTROOT come from the environment (set by the submitting line, recorded in Section 10).
set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
export PYTHONNOUSERSITE=1
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export OMP_NUM_THREADS=8
export TMPDIR=$T/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
read -r -a ENCS <<< "$ENCODERS"
ENC=${ENCS[${SLURM_ARRAY_TASK_ID:-0}]}
case $ENC in
  ijepa_gpuh2165|ijepa_gpuh1935|ijepa_samplematch162k|mae_matched|mae_matched_162k) TAB=$T/probe_runs_v3_$ENC.tsv ;;
  *) TAB=$T/probe_runs_v3.tsv ;;
esac
DS=(); for d in $DATASETS; do DS+=(--dataset "$d"); done
PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
while python3 -c "import socket,sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)) != 0)"; do PORT=$(( PORT + 1 )); done
echo "HOST=$(hostname) JOB=${SLURM_ARRAY_JOB_ID:-$SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0} ENC=$ENC TAB=$TAB START=$(date -Is)"
md5sum $T/probe_v3.py $T/eval_perpatch_v3.py $T/eval_transfer_v3.py
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=$PORT $T/eval_transfer_v3.py \
  --encoder $ENC --table $TAB "${DS[@]}" --out $OUTROOT ${EVAL_EXTRA:-}   # EVAL_EXTRA, 2026-11-17: --decoder_root probe_outputs_v3_retrain
echo "END=$(date -Is)"
