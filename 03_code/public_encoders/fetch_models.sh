#!/bin/bash
#SBATCH --job-name=ext_fetch
#SBATCH -p pcpu_digeo
#SBATCH -A digeo_cpu
#SBATCH -N 1
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 03:00:00
#SBATCH -w node10
#SBATCH -o /mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines/logs/fetch_%j.out
# Public files, no login. -w node10: a node u0175 already occupies, so the GAMMA node cap is unchanged.
set -euo pipefail
W=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines
export TMPDIR=$W/tmp/$SLURM_JOB_ID; mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
mkdir -p $W/weights/dinov3_sat_vitl_timm $W/weights/eodino
cd $W/weights/dinov3_sat_vitl_timm
B=https://huggingface.co/timm/vit_large_patch16_dinov3.sat493m/resolve/main
for f in config.json LICENSE.md README.md model.safetensors; do curl -sSfL --retry 5 -C - -o $f $B/$f; done
echo "8d18337f766102f951ac0ca543a22536f58caeb6b6c33cfef73326f866791286  model.safetensors" | sha256sum -c -
cd $W/weights/eodino
curl -sSfL --retry 5 -C - -o EO-DINO.dlpk "https://www.arcgis.com/sharing/rest/content/items/6cfabf212c8a42b7ac561a63da4f5161/data"
[ "$(stat -c %s EO-DINO.dlpk)" = 1174026028 ] || { echo "EO-DINO size mismatch"; exit 1; }
sha256sum EO-DINO.dlpk
unzip -l EO-DINO.dlpk
mkdir -p unpacked && unzip -q -n EO-DINO.dlpk -d unpacked
cd $W/weights && find . -type f -size -1M | xargs ls -l
sha256sum */*.* > $W/weights/SHA256SUMS
echo FETCH_DONE
