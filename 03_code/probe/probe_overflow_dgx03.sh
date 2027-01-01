#!/bin/bash
# Overflow for the sanity probes: when poddgx05 has no free GPUs, move ONE pending 2-GPU probe_sanity task from
# shared-dgx to dgxdigeo (poddgx03), only if our GPUs on poddgx03 + 2 <= 6 and poddgx03 has 2 idle GPUs.
# Author, 2026-10-27: "run probes on 2 gpus on poddgx03 if poddgx05 is not available we can sometime use 6 gpus
# but for longer runs never use more than 4 gpus". Long runs are never moved: only job name probe_sanity.
# Runs as a CPU-only job on dgxdigeo; stops when nothing is left to move for 30 h, or when STOP_OVERFLOW exists.
#SBATCH --job-name=probe_overflow
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=4-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/probe_overflow_%j.out
export SLURM_CONF=/cm/shared/apps/slurm/var/etc/slurm/slurm.conf
S=/cm/shared/apps/slurm/current/bin
T=/mnt/projects/digeo/dgx/u0175/trial14_ijepa
CAP=6                      # probes may take our poddgx03 total to 6; long runs stay within 4
log() { echo "$(date +%FT%T) $*"; }
gpus() { local v; v=$($S/scontrol show node "$1" | grep -o "$2=[^ ]*" | grep -o 'gres/gpu=[0-9]*' | cut -d= -f2); echo "${v:-0}"; }
ours_dgx03() {             # running on poddgx03 plus anything of ours pending in dgxdigeo
  { $S/squeue -u u0175 -w poddgx03 -t R -h -o '%b'; $S/squeue -u u0175 -p dgxdigeo -t PD -h -o '%b'; } |
    grep -o 'gpu:[0-9]*' | cut -d: -f2 | awk '{s+=$1} END {print s+0}'
}
idle=0
while [ ! -f $T/STOP_OVERFLOW ]; do
  cand=$($S/squeue -u u0175 -p shared-dgx -t PD -n probe_sanity -r -h -o '%i %r' | grep -E 'Resources|Priority' |
         sort -t_ -k1,1n -k2,2n | head -1 | cut -d' ' -f1)
  if [ -z "$cand" ]; then
    idle=$((idle + 1)); [ $idle -ge 360 ] && { log "nothing to move for 30 h; exiting"; break; }
  else
    idle=0
    f05=$(( $(gpus poddgx05 CfgTRES) - $(gpus poddgx05 AllocTRES) ))
    f03=$(( $(gpus poddgx03 CfgTRES) - $(gpus poddgx03 AllocTRES) ))
    mine=$(ours_dgx03)
    [ -n "${DRYRUN:-}" ] && log "DRYRUN candidate $cand: poddgx05 free $f05, poddgx03 free $f03, ours there $mine"
    if [ "$f05" -lt 2 ] && [ "$f03" -ge 2 ] && [ $((mine + 2)) -le $CAP ]; then
      if [ -n "${DRYRUN:-}" ]; then log "DRYRUN would move $cand (poddgx05 free $f05, poddgx03 free $f03, ours there $mine)"; break
      elif $S/scontrol update jobid="$cand" partition=dgxdigeo; then
        log "moved $cand to poddgx03 (poddgx05 free $f05, poddgx03 free $f03, ours there $mine -> $((mine + 2)))"
      else
        log "could not move $cand"
      fi
    fi
  fi
  sleep 300
done
log "stopped"
