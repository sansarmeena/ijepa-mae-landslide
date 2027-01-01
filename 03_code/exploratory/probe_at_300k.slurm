#!/bin/bash
# Fork FIX branch, step-300,000 full checkpoint (already written; the wait passes at once), converts it to a probe
# checkpoint (student/teacher only) and submits the declared sanity probes (1 % labels, seeds 0-2) on poddgx05.
# Declared in Section 10 on 2026-11-01 21:22 (author: "Save and start"): p01, decoder seeds 0-2, exploratory pair at 300k.
# A full checkpoint only gets its final name after it was written and verified (.partial -> rename).
#SBATCH --job-name=probe_at_300k
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/probe_at_300k_%j.out

export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
F=$R/trial14_ijepa_100pass
SRC=$F/checkpoints/state_step300000.ckpt
OUT=$F/probe_ckpts/ijepa_fork100_300k_step300000.ckpt
log() { echo "$(date +%FT%T) $*"; }
log "waiting for $SRC"
until [ -f "$SRC" ] && grep -qs "\[CKPT\] periodic: step 300000 ->" $F/run_logs/ijepa100_bw_*.out; do sleep 300; done
log "found: $(ls -l $SRC)"
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages TMPDIR=$T/tmp
cd $T
python3 fullckpt_to_probe_ckpt.py $SRC $OUT && md5sum $OUT || { log "conversion failed"; exit 1; }
printf "encoder\tckpt\trandom\trole\nijepa_fork100_300k\t%s\t0\tfork_sanity\n" $OUT > $T/probe_runs_sanity_fork300k.tsv
export PROBE_TABLE=$T/probe_runs_sanity_fork300k.tsv PROBE_RESULTS_ROOT=$T/sanity_results PROBE_OUTPUTS_ROOT=$T/sanity_outputs
P=$($S/sbatch --parsable --job-name=probe_sanity --partition=shared-dgx --array=0-2 submit_probes_v3.slurm)
log "probe job $P submitted"
