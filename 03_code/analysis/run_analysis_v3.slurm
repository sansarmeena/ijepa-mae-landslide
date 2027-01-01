#!/bin/bash
#SBATCH --job-name=analyse_v3
#SBATCH --partition=dgxdigeo,shared-dgx
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --chdir=/mnt/projects/digeo/dgx/u0175/trial14_ijepa
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/analyse_v3_%j.out
# Section 9 step 4: run the pre-registered analysis UNCHANGED (analyse_v3.py, MD5 0ed977a2...) on every contrast of
# Sections 6-7 plus amendment A1's primary pair. CPU only; writes analysis_v3/. Stops if the script or the frozen file
# differs from the recorded MD5, or if any input encoder has fewer than 18 results.
set -euo pipefail
T=/mnt/projects/digeo/dgx/u0175/trial14_ijepa
export TMPDIR=$T/tmp
echo "HOST=$(hostname) START=$(date -Is)"
md5sum analyse_v3.py PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md
[ "$(md5sum < analyse_v3.py | cut -c1-32)" = 0ed977a27aed5f092652bfcbc41275f8 ] || { echo "STOP analyse_v3.py MD5 changed"; exit 2; }
[ "$(md5sum < PREREGISTRATION_MAE_vs_IJEPA_FROZEN_20261019.md | cut -c1-32)" = 1266e3de26f359dce31d601cf2e93a0b ] || { echo "STOP frozen file MD5 changed"; exit 2; }
for e in ijepa_gpuh2165 mae_eff304k mae_eff226k ijepa_samplematch162k ijepa_gpuh1935 jepafv_162k random mae_matched; do
  n=$(ls probe_results_v3/$e/*.json | wc -l); echo "$e $n results"; [ "$n" -eq 18 ] || { echo "STOP $e incomplete"; exit 3; }
done
O=analysis_v3; mkdir -p $O
run() { echo "== $1 vs $2"; python3 analyse_v3.py probe_results_v3 $O/$3_$1_vs_$2 --a $1 --b $2; }
run ijepa_gpuh2165 mae_eff304k primary
for a in mae_eff226k ijepa_samplematch162k ijepa_gpuh1935 jepafv_162k; do
  run $a ijepa_gpuh2165 sec3; run $a mae_eff304k sec3
done
for a in ijepa_gpuh2165 mae_eff304k mae_eff226k ijepa_samplematch162k ijepa_gpuh1935 jepafv_162k mae_matched; do run $a random sec4; done
run ijepa_gpuh2165 mae_matched a1primary
md5sum $O/* > $O/MD5SUMS
echo "ANALYSE_V3_DONE $(date -Is)"
