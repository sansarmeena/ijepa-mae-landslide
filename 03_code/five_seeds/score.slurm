#!/bin/bash
#SBATCH --job-name=ij_score34
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=04:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/claude_ops/ijepa_seeds34/logs/score_%j.out
# Counts of decoder seeds 0-4 on the in-region test and both transfer sets; seeds 0-2 must repeat the registered counts.
set -euo pipefail
source /mnt/projects/digeo/dgx/u0175/claude_ops/ijepa_seeds34/env.sh
[ ! -e $W/transfer/$ENC ] || { echo "counts exist; not overwritten"; exit 1; }
python3 -m torch.distributed.run --nproc_per_node=2 --master_port=$PORT $W/eval_five.py --encoder $ENC --table $TAB \
  --decoder_root $W/probe_outputs --dataset inregion=$T/probe_data_v3/test_split/test \
  --dataset gdcld=$T/transfer_data_v3/gdcld_val/val --dataset l70k=$T/transfer_data_v3/landslide70k_test/val --out $W/transfer
python3 $W/check_counts.py
echo "END=$(date -Is)"
