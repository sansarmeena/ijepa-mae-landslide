# sourced by train.slurm and score.slurm; environment as in submit_probes_v3.slurm, every cache on project storage
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
R=/mnt/projects/digeo/dgx/u0175; T=$R/trial14_ijepa; W=$R/claude_ops/ijepa_seeds34; ENC=ijepa_gpuh2165
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
export XDG_CACHE_HOME=$W/cache TORCH_HOME=$W/cache/torch HF_HOME=$W/cache/hf MPLCONFIGDIR=$W/cache/mpl CUDA_CACHE_PATH=$W/cache/cuda TRITON_CACHE_DIR=$W/cache/triton TRITON_HOME=$W/cache/triton TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
export TMPDIR=$W/tmp/${SLURM_JOB_ID}; mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"; trap 'rm -rf "$TMPDIR"' EXIT
CKPT=$T/probe_ckpts/$ENC.ckpt; TAB=$T/probe_runs_v3_$ENC.tsv
md5sum -c - <<X || { echo "an input differs from the registered one"; exit 1; }
a120698e9d926b72e40cce4558fd5d9f  $CKPT
0d93b5e168718d47f0fee61fb9b339d6  $TAB
d5b37a709e9906803fc26ac234276b31  $T/probe_v3.py
037ae672dc2783c88979ae709263b6c6  $T/eval_perpatch_v3.py
9a500a3023cbbe8734da424a90cde33b  $T/eval_transfer_v3.py
X
PORT=$(( 20000 + SLURM_JOB_ID % 10000 ))
while python3 -c "import socket,sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)) != 0)"; do PORT=$(( PORT + 1 )); done
echo "HOST=$(hostname) JOB=$SLURM_JOB_ID PORT=$PORT START=$(date -Is)"
