#!/bin/bash
# Exploratory LiDAR subset: unpack the 187 difference tiles and build the LiDAR label shards from the HPC w2w shards.
set -euo pipefail
W=/mnt/projects/digeo/dgx/u0175/claude_ops/item5_wall2wall
export TMPDIR=$W/tmp_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
PY=/mnt/projects/digeo/dgx/u0175/miniconda3/envs/paper2/bin/python
cd $W/lidar_dh
echo "HOST=$(hostname) START=$(date -Is)"; md5sum lidar_dh_187tiles.tar $W/build_lidar_shards.py
tar xf lidar_dh_187tiles.tar; ls A A2 B C | grep -c tif
$PY -I $W/build_lidar_shards.py --w2w /mnt/projects/digeo/dgx/u0175/trial14_ijepa/probe_data_v3_w2w/w2w/test --lidar $W/lidar_dh --out /mnt/projects/digeo/dgx/u0175/trial14_ijepa/probe_data_v3_lidar
echo "END=$(date -Is)"
