#!/bin/bash
#SBATCH --job-name=ext_fetch2
#SBATCH -p pcpu_digeo
#SBATCH -A digeo_cpu
#SBATCH -c 1
#SBATCH --mem=4G
#SBATCH -t 00:20:00
#SBATCH -w node10
#SBATCH -o /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/logs/fetch2_%j.out
set -euo pipefail
D=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/weights/dinov3_code
S=6876159a11b4df116f30f667f8c9888617df0751
export TMPDIR=$D/../../tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR $D; trap 'rm -rf "$TMPDIR"' EXIT
curl -sSfL -o $D/src.tar.gz https://codeload.github.com/facebookresearch/dinov3/tar.gz/$S
sha256sum $D/src.tar.gz; tar -xzf $D/src.tar.gz -C $D --strip-components=1
grep -n "^import\|^from" $D/dinov3/hub/backbones.py $D/dinov3/models/vision_transformer.py
grep -n "SAT493M" -B3 -A45 $D/dinov3/hub/backbones.py | sed -n 1,260p
echo FETCH2_DONE
