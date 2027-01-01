#!/bin/bash
#SBATCH --job-name=fig_examples
#SBATCH --account=dgxdigeo
#SBATCH --partition=shared-dgx
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/mnt/projects/digeo/dgx/u0175/trial14_ijepa/run_logs/fig_examples_%j.out
# Landslide example figure: picks patches by a fixed rule and runs the saved final decoders on them (1 GPU).
set -euo pipefail
R=/mnt/projects/digeo/dgx/u0175
T=$R/trial14_ijepa
F=$T/fig_examples
export PYTHONNOUSERSITE=1
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export OMP_NUM_THREADS=8
export TMPDIR=$T/tmp/fx_${SLURM_JOB_ID}
mkdir -p "$TMPDIR"; trap 'rm -rf "$TMPDIR"' EXIT
echo "HOST=$(hostname) JOB=$SLURM_JOB_ID START=$(date -Is)"
md5sum $F/fig_examples_infer.py $T/eval_perpatch_v3.py $T/probe_v3.py
python3 $F/fig_examples_infer.py --out $F/out
echo "END=$(date -Is)"
