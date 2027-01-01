# sourced by every external_baselines job; same environment as submit_probes_v3.slurm
export PATH=/cm/shared/apps/slurm/current/bin:$PATH
R=/mnt/projects/digeo/dgx/u0175; T=$R/trial14_ijepa; W=$R/claude_ops/external_baselines; C=$W/code
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 OMP_NUM_THREADS=8
export PYTHONPATH=$R/numpy_override:$R/pytorch_env/site-packages
unset PYTHONOPTIMIZE
export CUDA_CACHE_PATH=$W/cache/cuda TRITON_CACHE_DIR=$W/cache/triton TRITON_HOME=$W/cache/triton MPLCONFIGDIR=$W/cache/mpl TORCHINDUCTOR_CACHE_DIR=$W/cache/inductor
export TMPDIR=$W/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-x}; export XDG_CACHE_HOME=$W/cache HF_HOME=$W/cache/hf TORCH_HOME=$W/cache/torch HF_HUB_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME"; trap 'rm -rf "$TMPDIR"' EXIT
PORT=$(( 20000 + (SLURM_JOB_ID + 100 * ${SLURM_ARRAY_TASK_ID:-0}) % 10000 ))
run2() {                                         # two GPUs; a free port is looked up for every call
  while python3 -c "import socket,sys; sys.exit(socket.socket().connect_ex(('127.0.0.1', $PORT)) != 0)"; do PORT=$(( PORT + 1 )); done
  python3 -m torch.distributed.run --nproc_per_node=2 --master_port=$PORT "$@"; PORT=$(( PORT + 1 ))
}
MAE=$R/ARCHIVE_MAEJEPA_PAPER_2026-09-30/02_checkpoints/MAE_eff304k__TABLE4_multiseed_and_controls__sha256_f091988d.ckpt
declare -A CK=([dinov3_sat_vitl]=$W/weights/dinov3_sat_vitl_timm/model.safetensors [eodino_rgb]=$W/weights/eodino/unpacked/eodino_vitl16.pt [mae_eff304k]=$MAE)
GD=$T/transfer_data_v3/gdcld_val/val; LK=$T/transfer_data_v3/landslide70k_test/val; IR=$T/probe_data_v3/test_split/test
[ "$(awk -F'\t' '$1=="mae_eff304k"{print $2}' $T/probe_runs_v3.tsv)" = "$MAE" ] || { echo "MAE checkpoint differs from the registered table"; exit 1; }
manifest() { md5sum $C/*.py $C/env_ext.sh $C/checks.slurm $C/probes.slurm $C/score.slurm $T/probe_v3.py $T/eval_perpatch_v3.py $T/eval_transfer_v3.py \
  ${CK[@]} $W/weights/eodino/unpacked/EODINOModel.py $T/probe_runs_v3.tsv; }      # everything the runs depend on
# Which code and weights made a decoder (train_id) or a count file (score_id), read from the manifest of the checks.
# An output is reused only if its stamp equals the current id; anything else is moved aside, never mixed in.
pick() { grep -E "/($1)\$" $W/CHECKS_PASSED | md5sum | cut -d' ' -f1; }
TR='env_ext.sh|probes.slurm|ext_encoders.py|probe_ext.py|probe_v3.py|EODINOModel.py|model.safetensors|eodino_vitl16.pt|MAE_eff304k__[^/]*.ckpt'
train_id() { pick "$TR"; }
score_id() {                                     # $1 = encoder; also tied to its five decoder files, in seed order
  local s f=(); for s in 0 1 2 3 4; do
    if [ $1 = mae_eff304k ] && [ $s -lt 3 ]; then f+=($T/probe_outputs_v3/$1/p100_s$s/*/decoder_final.pt); else f+=($W/probe_outputs/$1/p100_s$s/*/decoder_final.pt); fi
  done
  [ ${#f[@]} = 5 ] || return 1
  { pick "$TR|eval_transfer_ext.py|eval_transfer_v3.py|eval_perpatch_v3.py"; md5sum "${f[@]}"; } | md5sum | cut -d' ' -f1
}
stamped() { [ -f "$1" ] && [ "$(cat "$1")" = "$2" ]; }
aside() { if [ -e "$1" ]; then mkdir -p $W/aside; mv "$1" "$W/aside/$(echo "${1#$W/}" | tr / _)_$SLURM_JOB_ID"; fi; }
cd $W
echo "HOST=$(hostname) JOB=$SLURM_JOB_ID START=$(date -Is)"
