#!/bin/bash
#SBATCH --job-name=probe_at_842k
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/probe_at_842k_%j.out
# Fork final snapshot (step 842,000) -> probe checkpoint with snapshot_to_probe_ckpt.py, key/shape check against the
# fork's 300k probe checkpoint (must match exactly, else nothing is probed), then the declared exploratory probe:
# full v3 protocol (6 fractions x seeds 0-2 = 18 tasks, %2) into sanity_results/ijepa_fork100_842k/.
# Declared in Section 10 on 2026-11-30.
set -euo pipefail
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
F=$R/trial14_ijepa_100pass
SRC=$F/snapshots/ijepa_final_step842000.pt
REF=$F/probe_ckpts/ijepa_fork100_300k_step300000.ckpt
OUT=$F/probe_ckpts/ijepa_fork100_842k_step842000.ckpt
TAB=$T/probe_runs_sanity_fork842k.tsv
log() { echo "$(date +%FT%T) $*"; }
[ -e "$OUT" ] && { log "probe checkpoint exists, refusing: $OUT"; exit 1; }
[ -e "$T/sanity_results/ijepa_fork100_842k" ] && { log "result folder exists, refusing"; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export TMPDIR=$T/tmp/$SLURM_JOB_ID; mkdir -p $TMPDIR; trap 'rm -rf "$TMPDIR"' EXIT
cd $T
log "snapshot: $(ls -l $SRC)"; md5sum $SRC
python3 snapshot_to_probe_ckpt.py $SRC $OUT
md5sum $OUT
python3 - "$OUT" "$REF" <<'EOF'
import sys, torch
a = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["state_dict"]
b = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["state_dict"]
sa, sb = {k: tuple(v.shape) for k, v in a.items()}, {k: tuple(v.shape) for k, v in b.items()}
bad = [k for k in set(sa) | set(sb) if sa.get(k) != sb.get(k)]
print(f"KEYCHECK new {len(sa)} ref {len(sb)} mismatched {len(bad)}", bad[:10])
sys.exit(0 if not bad and len(sa) == 778 else 1)
EOF
printf "encoder\tckpt\trandom\trole\nijepa_fork100_842k\t%s\t0\tfork_sanity\n" $OUT > $TAB
md5sum $TAB
export PROBE_TABLE=$TAB PROBE_RESULTS_ROOT=$T/sanity_results PROBE_OUTPUTS_ROOT=$T/sanity_outputs
P=$($S/sbatch --parsable --job-name=probe_sanity --partition=shared-dgx --array=0-17%2 submit_probes_v3.slurm)
log "probe array $P submitted"
