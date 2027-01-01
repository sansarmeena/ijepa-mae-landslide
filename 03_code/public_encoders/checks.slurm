#!/bin/bash
#SBATCH --job-name=ext_checks
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/logs/checks_%j.out
# Section 8, checks 1-5. Any failure stops the job; CHECKS_PASSED is written only at the very end.
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code/env_ext.sh
ENCODERS=${ENCODERS:-dinov3_sat_vitl eodino_rgb}     # only if check 3 drops EO-DINO: ENCODERS=dinov3_sat_vitl, then report it
rm -f $W/CHECKS_PASSED $W/VISUAL_OK $W/CHECKED_ENCODERS; manifest > $TMPDIR/manifest; cat $TMPDIR/manifest
python3 $C/test_summarise_ext.py; python3 $C/test_counts_ext.py
python3 $C/checks_ext.py features $ENCODERS
for e in $ENCODERS; do
  run2 $C/probe_ext.py --ext_encoder $e --smoke --ckpt ${CK[$e]} --mode frozen_decoder --data_dir $T/probe_data_v3/p100 \
    --test_data_dir $T/probe_data_v3/test_split --out_dir $W/smoke/$SLURM_JOB_ID/$e --results_json $W/smoke/$SLURM_JOB_ID/$e.json \
    --epochs 1 --batch_size 16 --gpus 2 --steps_per_epoch 50 --encoder_depth 24 --seed 0 --ablation_name smoke_$e
done
python3 $C/checks_ext.py readable
[ -e $W/check1 ] && mv $W/check1 $W/check1_before_$SLURM_JOB_ID
run2 $C/eval_transfer_ext.py --encoder mae_eff304k --seeds 0 1 2 --dataset inregion=$IR --dataset gdcld=$GD --dataset l70k=$LK --out $W/check1
python3 $C/checks_ext.py reproduce
python3 $C/checks_ext.py scorer check1 mae_eff304k
md5sum -c --quiet $TMPDIR/manifest          # nothing changed while the checks ran
echo mae_eff304k $ENCODERS > $W/CHECKED_ENCODERS
cp $TMPDIR/manifest $W/CHECKS_PASSED.part && mv $W/CHECKS_PASSED.part $W/CHECKS_PASSED
echo "NEXT: look at check4/*.png; only if rows and columns match: md5sum < CHECKS_PASSED > VISUAL_OK"
echo "CHECKS_PASSED END=$(date -Is)"
