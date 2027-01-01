#!/bin/bash
# PRE-REGISTERED (amendment A1): probe the recipe-matched MAE on protocol A, 6 fractions x decoder seeds 0-2,
# results in probe_results_v3/. Primary: the pairing snapshot at the paired step (302,000) -> encoder `mae_matched`.
# Secondary: the 162,000 snapshot -> encoder `mae_matched_162k`. Run only after the paired step is fixed in
# Section 10. All checksums and conversions run as Slurm jobs; refuses to overwrite anything.
# usage (on podhead1):  bash probe_a1_mae_matched.sh
set -euo pipefail
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages TMPDIR=$T/tmp
RUN="$S/srun -A dgxdigeo -p dgxdigeo -c 4 --mem=64G -t 01:00:00"
one() {  # encoder, snapshot, expected MD5 prefix of the snapshot, role
  local ENC=$1 SRC=$T/a1_snapshots/$2 WANT=$3 ROLE=$4 OUT=$T/probe_ckpts/$1.ckpt TAB=$T/probe_runs_v3_$1.tsv
  [ -e "$OUT" ] && { echo "$OUT exists: not overwritten"; exit 1; }
  [ -e "$TAB" ] && { echo "$TAB exists: nothing submitted"; exit 1; }
  [ -d "$T/probe_results_v3/$ENC" ] && { echo "results for $ENC exist: nothing submitted"; exit 1; }
  local M; M=$($RUN -J a1_md5 md5sum "$SRC"); echo "$M"
  [ "${M:0:8}" = "$WANT" ] || { echo "snapshot MD5 is not $WANT...: stopped"; exit 1; }
  $RUN -J a1_convert python3 $T/mae_snapshot_to_probe_ckpt.py "$SRC" "$OUT"
  $RUN -J a1_md5 md5sum "$OUT"
  for i in $(seq 60); do [ -e "$OUT" ] && break; sleep 5; done   # NFS: wait until the head node sees the file
  printf "encoder\tckpt\trandom\trole\n%s\t%s\t0\t%s\n" "$ENC" "$OUT" "$ROLE" > $TAB
  md5sum $TAB
  local J; J=$(PROBE_TABLE=$TAB $S/sbatch --parsable --array=0-17%2 $T/submit_probes_v3.slurm)
  echo "$(date +%FT%T) $ENC: pre-registered probe array $J (6 fractions x seeds 0-2) from $OUT"
}
cd $T
md5sum submit_probes_v3.slurm probe_v3.py mae_snapshot_to_probe_ckpt.py
one mae_matched      mae_pair_302k_step302000.pt              1365fc51 a1_primary_paired_step
one mae_matched_162k mae_samplematch_jepafv162k_step162000.pt 0c6cc4a2 a1_secondary_162k
