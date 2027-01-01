#!/bin/bash
# EXPLORATORY (not pre-registered; declared in Section 10 before submission): probe the FINISHED u0386 100-pass
# MAE (step 842,000) on protocol A, all six fractions x decoder seeds 0-2 (18 tasks, at most 2 at a time, nice 50
# so the pre-registered probes go first), to compare with the published MAEs eff304k and eff226k and with random.
# Same as probe_mae_u0386.sh except --array=0-17%2 and --nice=50. Results in sanity_results/, which analyse_v3.py
# never reads.
# usage (on podhead1):  bash probe_mae_u0386_allfrac.sh <copied snapshot> <label, e.g. 842k>
set -euo pipefail
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
SRC=$1
ENC=mae_u0386_100pass_$2
OUT=$R/trial14_mae_100pass/probe_ckpts/$ENC.ckpt
[ -e "$OUT" ] && { echo "$OUT exists: not overwritten"; exit 1; }
[ -d "$T/sanity_results/$ENC" ] && { echo "results for $ENC exist: nothing submitted"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages TMPDIR=$T/tmp
# CPU only, no GPU: the conversion does not count against the 4-GPU limit on poddgx03
$S/srun -A dgxdigeo -p dgxdigeo -c 4 --mem=64G -t 01:00:00 -J mae_probe_convert \
  python3 $T/mae_snapshot_to_probe_ckpt.py "$SRC" "$OUT"
md5sum "$OUT"
printf "encoder\tckpt\trandom\trole\n%s\t%s\t0\tmae_u0386_exploratory\n" "$ENC" "$OUT" > $T/probe_runs_sanity_$ENC.tsv
md5sum $T/probe_runs_sanity_$ENC.tsv
export PROBE_TABLE=$T/probe_runs_sanity_$ENC.tsv PROBE_RESULTS_ROOT=$T/sanity_results PROBE_OUTPUTS_ROOT=$T/sanity_outputs
J=$($S/sbatch --parsable --job-name=probe_sanity --partition=shared-dgx --nice=50 --array=0-17%2 $T/submit_probes_v3.slurm)
echo "$(date +%FT%T) $ENC: probe array $J (6 fractions x seeds 0-2) from $OUT"
