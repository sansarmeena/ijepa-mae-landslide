#!/bin/bash
# PRE-REGISTERED I-JEPA probes, started as soon as the snapshot exists (Section 10, 2026-11-01 21:22: timing change
# only). Waits on a CPU for the run to write and log the snapshot, converts it with snapshot_to_probe_ckpt.py (student
# probed), writes a one-row table and submits protocol A, all six fractions, decoder seeds 0-2 (18 tasks, at most
# 2 at a time) through the unchanged submit_probes_v3.slurm into probe_results_v3/.
# usage: sbatch --export=NONE probe_ijepa_snapshot.slurm <tag> <encoder name>
#   tags: samplematch_jepafv162k -> ijepa_samplematch162k | gpuh1935 -> ijepa_gpuh1935 | gpuh2165 -> ijepa_gpuh2165
#SBATCH --job-name=wait_ijepa_snap
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=16-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/wait_ijepa_snap_%j.out

set -uo pipefail
TAG=$1; ENC=$2
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
log() { echo "$(date +%FT%T) $*"; }
case "$TAG:$ENC" in
  samplematch_jepafv162k:ijepa_samplematch162k|gpuh1935:ijepa_gpuh1935|gpuh2165:ijepa_gpuh2165) ;;
  *) log "unknown tag/encoder pair $TAG $ENC"; exit 1 ;;
esac
log "waiting for the $TAG snapshot"
until grep -qs "\[SNAPSHOT\] $TAG: " $T/run_logs/ijepa14_full_*.out; do sleep 600; done
SRC=$(grep -h "\[SNAPSHOT\] $TAG: " $T/run_logs/ijepa14_full_*.out | tail -1 | sed -E "s/.*\[SNAPSHOT\] $TAG: ([^ ]+) .*/\1/")
log "snapshot logged: $SRC"
[ -f "$SRC" ] || { log "snapshot file missing"; exit 1; }
md5sum "$SRC"
OUT=$T/probe_ckpts/$ENC.ckpt
[ -e "$OUT" ] && { log "$OUT already exists: not overwritten"; exit 1; }
[ -d $T/probe_results_v3/$ENC ] && { log "results for $ENC already exist: nothing submitted"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages TMPDIR=$T/tmp
cd $T
python3 snapshot_to_probe_ckpt.py "$SRC" "$OUT" && md5sum "$OUT" || { log "conversion failed"; exit 1; }
TAB=$T/probe_runs_v3_$ENC.tsv
printf "encoder\tckpt\trandom\trole\n%s\t%s\t0\tprimary_or_secondary_ijepa\n" "$ENC" "$OUT" > $TAB
md5sum $TAB submit_probes_v3.slurm probe_v3.py
export PROBE_TABLE=$TAB
unset PROBE_RESULTS_ROOT PROBE_OUTPUTS_ROOT                     # pre-registered: default probe_results_v3/
for v in $(env | grep -o '^SLURM_[A-Z_]*' | grep -vx SLURM_CONF); do unset "$v"; done   # this job's own settings must not leak into the array
P=$($S/sbatch --parsable --array=0-17%2 submit_probes_v3.slurm)
log "$ENC: pre-registered probe array $P (6 fractions x seeds 0-2) from $OUT"
