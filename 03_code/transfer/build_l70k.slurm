#!/bin/bash
#SBATCH --job-name=build_l70k
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/build_l70k_%j.out
# Endpoint 6: Landslide70K (CAS + LMHLD test, no RLZX) shards with the preprint builder, paths only changed.
# Declared in Section 10 on 2026-12-08 13:31.
set -euo pipefail
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
OUT=$T/transfer_data_v3/landslide70k_test
B=$R/claude_ops/item6_transfer/make_landslide70k_all_test_shards_512.py
[ -e "$OUT" ] && { echo "output exists, refusing: $OUT"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages:/mnt/projects/digeo/dgx/u0035/sansar_geo/pytorch_env/site-packages
export TMPDIR=$T/tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
md5sum $B
python3 -c "import rasterio, PIL, numpy; print('rasterio', rasterio.__version__, 'numpy', numpy.__version__)"
python3 $B
cd $T/transfer_data_v3
ls landslide70k_test/val/*.tar | wc -l
md5sum landslide70k_test/val/*.tar > SHARDS_landslide70k_test.md5
md5sum SHARDS_landslide70k_test.md5
ls -l landslide70k_test/
echo DONE
