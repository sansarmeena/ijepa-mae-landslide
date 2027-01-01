#!/bin/bash
# Benchmark v3 (pre-registration Section 3): CPU only, reads the v2 shards, writes landslide_shards_v3.
#SBATCH --job-name=bench_v3
#SBATCH --account=dgxdigeo
#SBATCH --partition=dgxdigeo
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/bench_v3_%j.out
#SBATCH --error=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/bench_v3_%j.err

set -euo pipefail
R=/mnt/projects/digeo/dgx/u0175
echo "HOST=$(hostname) JOB=$SLURM_JOB_ID START=$(date -Is)"
python3 $R/trial14_ijepa/build_benchmark_v3.py --src $R/landslide_shards --out $R/landslide_shards_v3
echo "END=$(date -Is)"
