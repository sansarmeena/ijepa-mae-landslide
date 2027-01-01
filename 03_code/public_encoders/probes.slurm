#!/bin/bash
#SBATCH --job-name=ext_probe
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/logs/probe_%A_%a.out
# Submitted by submit_runs.sh: block A, then block B (afterok), at most 2 tasks (4 GPUs) per node.
# The 12 runs of section 5. Tasks 0-4 DINOv3 seeds 0-4, 5-6 mae_eff304k seeds 3-4 (unmodified probe_v3.py), 7-11 EO-DINO.
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code/env_ext.sh
[ -f $W/CHECKS_PASSED ] || { echo "checks have not passed"; exit 1; }
[ -s $W/CHECKS_PASSED ] && md5sum -c --quiet $W/CHECKS_PASSED || { echo "code changed since the checks"; exit 1; }
[ "$(md5sum < $W/CHECKS_PASSED)" = "$(cat $W/VISUAL_OK 2>/dev/null)" ] || { echo "check 4 pictures not approved for this code"; exit 1; }
i=$SLURM_ARRAY_TASK_ID
if   [ $i -le 4 ]; then ENC=dinov3_sat_vitl; SEED=$i
elif [ $i -le 6 ]; then ENC=mae_eff304k;     SEED=$(( i - 2 ))
else                    ENC=eodino_rgb;      SEED=$(( i - 7 )); fi
RES=$W/probe_results/$ENC/p100_s$SEED.json; OUT=$W/probe_outputs/$ENC/p100_s$SEED
echo "ENC=$ENC SEED=$SEED"; grep -qw $ENC $W/CHECKED_ENCODERS || { echo "$ENC was not checked"; exit 1; }
ID=$(train_id)
stamped $OUT/TRAIN_ID $ID || { aside $OUT; aside $RES; mkdir -p $OUT; echo $ID > $OUT/TRAIN_ID; }
[ -f "$RES" ] && { echo "result exists, same code"; exit 0; }
ARGS=(--ckpt ${CK[$ENC]} --mode frozen_decoder --data_dir $T/probe_data_v3/p100 --test_data_dir $T/probe_data_v3/test_split
      --out_dir $OUT --results_json $RES --epochs 20 --batch_size 16 --gpus 2 --steps_per_epoch 500 --seed $SEED
      --ablation_name ${ENC}_p100_s$SEED)
ls $OUT/*/fit_state.json >/dev/null 2>&1 && ARGS+=(--eval_only)
if [ $ENC = mae_eff304k ]; then run2 $T/probe_v3.py "${ARGS[@]}" --encoder_depth 48
else run2 $C/probe_ext.py --ext_encoder $ENC "${ARGS[@]}" --encoder_depth 24; fi
echo "END=$(date -Is)"
