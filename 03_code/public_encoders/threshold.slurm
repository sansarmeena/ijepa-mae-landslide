#!/bin/bash
#SBATCH --job-name=ext_thresh
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/threshold/log_%j.out
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code/env_ext.sh
md5sum -c --quiet $W/CHECKS_PASSED || { echo "code changed since the checks"; exit 1; }
md5sum $W/threshold/margin_hist.py $W/threshold/METHOD.md
VA=$T/probe_data_v3/p100/val; O=$W/threshold/hist
for e in dinov3_sat_vitl eodino_rgb mae_eff304k; do
  [ -f $O/$e/DONE ] && continue
  run2 $W/threshold/margin_hist.py --encoder $e --dataset l70k=$LK --dataset gdcld=$GD --dataset erval=$VA --per_patch l70k --out $O
done
echo "END=$(date -Is)"
