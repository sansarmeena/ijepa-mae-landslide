#!/bin/bash
#SBATCH --job-name=gdcld_fetch
#SBATCH -p pcpu_digeo
#SBATCH -A digeo_cpu
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 12:00:00
#SBATCH -o /mnt/projects/digeo/dgx/u0175/claude_ops/item6_transfer/gdcld_%j.out
# Item 6 (transfer): re-obtain the GDCLD validation split from Zenodo 13612636 (v2, val_data.zip,
# md5 26d0084604075973831e630a82c9c419) and rebuild the preprint's shards with its own builder
# (build_gdcld_shards.py 244dbb0c..., unchanged: 4 x 512 tiles per 1024 tile, drop patches with pixel std < 1).
set -euo pipefail
R=/mnt/projects/digeo/dgx/u0175
W=$R/claude_ops/item6_transfer
D=$R/datasets_transfer/gdcld_zenodo13612636
OUT=$R/trial14_ijepa/transfer_data_v3/gdcld_val
export TMPDIR=$W/tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR $D; trap 'rm -rf "$TMPDIR"' EXIT
cd $D
if [ ! -f val_data.zip ] || [ "$(md5sum < val_data.zip | cut -d' ' -f1)" != 26d0084604075973831e630a82c9c419 ]; then
  wget -q -c -O val_data.zip "https://zenodo.org/api/records/13612636/files/val_data.zip/content"
fi
echo "md5: $(md5sum val_data.zip)"
[ "$(md5sum < val_data.zip | cut -d' ' -f1)" = 26d0084604075973831e630a82c9c419 ] || { echo "MD5 MISMATCH"; exit 1; }
[ -d unzipped ] || { mkdir -p unzipped && unzip -q val_data.zip -d unzipped; }
find unzipped -maxdepth 3 -type d | head; echo "tifs: $(find unzipped -name '*.tif' | wc -l)"
ROOT=$D/$(dirname "$(find unzipped -type d -name val_data | head -1)")
[ -e "$OUT" ] && { echo "output exists, refusing: $OUT"; exit 1; }
$R/miniconda3/envs/paper2/bin/python $W/build_gdcld_shards.py --data_root "$ROOT" --out_dir "$OUT" --split val
ls $OUT | head; (cd $OUT && find . -name '*.tar' | sort | xargs md5sum > ../SHARDS_gdcld_val.md5); wc -l $R/trial14_ijepa/transfer_data_v3/SHARDS_gdcld_val.md5
echo DONE
