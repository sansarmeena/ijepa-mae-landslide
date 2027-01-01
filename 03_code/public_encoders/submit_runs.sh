#!/bin/bash
# Run once on the DGX login after the checks: bash submit_runs.sh. Amendment 2: 2 tasks (4 GPUs) at most per node, A before B.
set -euo pipefail
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
W=/mnt/projects/digeo/dgx/u0175/claude_ops/external_baselines; C=$W/code
[ -s $W/CHECKS_PASSED ] && [ "$(md5sum < $W/CHECKS_PASSED)" = "$(cat $W/VISUAL_OK)" ] || { echo "checks or pictures not approved"; exit 1; }
[ -z "$(squeue -h -u "$USER" -n ext_probe,ext_score -o %i)" ] || { echo "our runs are already in the queue"; exit 1; }
A5=$(sbatch --parsable -p shared-dgx --array=0,1,2,5%2 $C/probes.slurm)
A3=$(sbatch --parsable -p dgxdigeo   --array=3,4,6%2   $C/probes.slurm)
B5=$(sbatch --parsable -p shared-dgx --array=7-9%2   --dependency=afterok:$A5:$A3 $C/probes.slurm)
B3=$(sbatch --parsable -p dgxdigeo   --array=10,11%2 --dependency=afterok:$A5:$A3 $C/probes.slurm)
S=$(sbatch --parsable -p dgxdigeo --dependency=afterok:$B5:$B3 $C/score.slurm)
echo "A: $A5 (poddgx05) $A3 (poddgx03)  B: $B5 $B3  score: $S" | tee -a $W/logs/submissions.txt
