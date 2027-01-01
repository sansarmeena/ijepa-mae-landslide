#!/bin/bash
# Section 6 item 5: fetch the 1,475 v3 test tiles from RER ImageServer and build recut + wall-to-wall shards (HPC CPU node).
set -euo pipefail
W=/mnt/projects/digeo/dgx/u0175/claude_ops/item5_wall2wall
export TMPDIR=$W/tmp_$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
PY=/mnt/projects/digeo/dgx/u0175/miniconda3/envs/paper2/bin/python
cd $W
echo "HOST=$(hostname) START=$(date -Is)"; md5sum fetch_test_tiles.py build_w2w_shards.py test_pairs_index.tsv
$PY -I fetch_test_tiles.py test_pairs_index.tsv $W/tiles 8
n=$(ls $W/tiles/*.tif.md5 | wc -l); echo "tiles $n"; [ "$n" -eq 1475 ] || exit 3
$PY -I build_w2w_shards.py --tiles $W/tiles --index test_pairs_index.tsv --shp /mnt/projects/digeo/dgx/u0175/Landslides_Rer/RER2023_V1_epsg25832.shp --out /mnt/projects/digeo/dgx/u0175/trial14_ijepa/probe_data_v3_w2w --workers 14
echo "END=$(date -Is)"
