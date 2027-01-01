#!/bin/bash
#SBATCH --job-name=ij_seed34
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --array=3-4
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/ijepa_seeds34/logs/train_%A_%a.out
# Exploratory p100 decoder seeds 3 and 4 of ijepa_gpuh2165. Task id = seed. Settings of submit_probes_v3.slurm.
# Output stays outside probe_results_v3/, so the registered analysis never reads it.
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/ijepa_seeds34/env.sh
SEED=$SLURM_ARRAY_TASK_ID; RES=$W/probe_results/$ENC/p100_s$SEED.json; OUT=$W/probe_outputs/$ENC/p100_s$SEED
[ -f "$RES" ] && { echo "result exists"; exit 0; }
mkdir -p "$(dirname "$RES")" "$OUT"
EXTRA=(); ls "$OUT"/*/fit_state.json >/dev/null 2>&1 && EXTRA+=(--eval_only)
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=$PORT $T/probe_v3.py \
  --ckpt "$CKPT" --mode frozen_decoder --data_dir $T/probe_data_v3/p100 --test_data_dir $T/probe_data_v3/test_split \
  --out_dir "$OUT" --results_json "$RES" --epochs 20 --batch_size 16 --gpus 2 --steps_per_epoch 500 --encoder_depth 48 \
  --seed $SEED --ablation_name "${ENC}_p100_s${SEED}" "${EXTRA[@]}"
echo "END=$(date -Is)"
