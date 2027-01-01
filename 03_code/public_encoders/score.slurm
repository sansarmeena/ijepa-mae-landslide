#!/bin/bash
#SBATCH --job-name=ext_score
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/logs/score_%j.out
# Runs once, after all 12 probes: counts for the three encoders, the scorer self-check, then the rule of section 6.
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/code/env_ext.sh
[ -s $W/CHECKS_PASSED ] && md5sum -c --quiet $W/CHECKS_PASSED || { echo "code changed since the checks"; exit 1; }
ENCS=${ENCS:-mae_eff304k dinov3_sat_vitl eodino_rgb}; NOV=()                  # block B dropped: ENCS="mae_eff304k dinov3_sat_vitl" NOV_REASON=...
[ -n "${NOV_REASON:-}" ] && NOV=(--no_verdict "$NOV_REASON")
python3 $C/summarise_ext.py --check6 "${NOV[@]}"     # check 6, before any transfer scoring
for d in $(for e in $ENCS; do ls -d $W/probe_outputs/$e/p100_s*; done); do
  stamped $d/TRAIN_ID $(train_id) || { echo "$d was not made by the checked code"; exit 1; }
done
for e in $ENCS; do
  SID=$(score_id $e)
  [ -f $W/transfer/$e/DONE ] && stamped $W/transfer/$e/SCORE_ID $SID && continue
  aside $W/transfer/$e                           # unfinished, or made by other code
  run2 $C/eval_transfer_ext.py --encoder $e --seeds 0 1 2 3 4 --dataset inregion=$IR --dataset gdcld=$GD --dataset l70k=$LK --out $W/transfer
  [ $(score_id $e) = $SID ] && echo $SID > $W/transfer/$e/SCORE_ID
done
python3 $C/checks_ext.py scorer transfer $ENCS
python3 $C/summarise_ext.py "${NOV[@]}"
echo "END=$(date -Is)"
