#!/bin/bash
#SBATCH --job-name=analyse_v3_a1sec
#SBATCH --partition=dgxdigeo,shared-dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --chdir=/mnt/projects/digeo/dgx/u0175/trial14_ijepa
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/analyse_v3_a1sec_%j.out
# A1 secondary pair, as promised in the 2026-11-16 20:51 Section 10 row: analyse_v3.py UNCHANGED (MD5 0ed977a2...),
# ijepa_samplematch162k vs mae_matched_162k, plus mae_matched_162k vs random (Section 6 item 4, as done for mae_matched).
# Stops if the script or the frozen file differs from the recorded MD5, or if any input encoder has fewer than 18 results.
set -euo pipefail
T=/mnt/projects/digeo/dgx/u0175/trial14_ijepa
export TMPDIR=$T/tmp
echo "HOST=$(hostname) START=$(date -Is)"
md5sum analyse_v3.py PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md
[ "$(md5sum < analyse_v3.py | cut -c1-32)" = 0ed977a27aed5f092652bfcbc41275f8 ] || { echo "STOP analyse_v3.py MD5 changed"; exit 2; }
[ "$(md5sum < PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md | cut -c1-32)" = 1266e3de26f359dce31d601cf2e93a0b ] || { echo "STOP frozen file MD5 changed"; exit 2; }
for e in ijepa_samplematch162k mae_matched_162k random; do
  n=$(ls probe_results_v3/$e/*.json | wc -l); echo "$e $n results"; [ "$n" -eq 18 ] || { echo "STOP $e incomplete"; exit 3; }
done
O=analysis_v3; mkdir -p $O
run() { echo "== $1 vs $2"; python3 analyse_v3.py probe_results_v3 $O/$3_$1_vs_$2 --a $1 --b $2; }
run ijepa_samplematch162k mae_matched_162k a1secondary
run mae_matched_162k random sec4
md5sum $O/a1secondary_* $O/sec4_mae_matched_162k_vs_random.* > $O/MD5SUMS_a1sec
echo "ANALYSE_V3_A1SEC_DONE $(date -Is)"
