#!/bin/bash
# Shared launch settings for the two Slurm entry points.
set -eo pipefail

version=$1
shift
case "$version" in
  v1) default_output=runs/train/a100-4gpu-full ;;
  v2) default_output=runs/train/v2-a100-4gpu-full ;;
  *) echo "Expected v1 or v2." >&2; exit 2 ;;
esac

if [[ -z ${SLURM_JOB_ID:-} ]]; then
  echo 'Submit this script with sbatch from the X-VGGT checkout.' >&2
  exit 2
fi

project_root=${SLURM_SUBMIT_DIR:-$PWD}
if [[ ! -f "$project_root/src/xvggt/train.py" ]]; then
  echo "Submit from the root of the clean X-VGGT checkout. Got $project_root." >&2
  exit 2
fi
cd "$project_root"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate xvggt
set -u
export PYTHONPATH="$project_root/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"

megadepth_root=${XVGGT_MEGADEPTH_ROOT:-/home/da625117/datasets/aerialmd}
kitti_root=${XVGGT_KITTI_ROOT:-/home/da625117/datasets/kitti_temp}
metropolis_root=${XVGGT_METROPOLIS_ROOT:-/home/da625117/datasets/MapillaryMetropolis/processed}
base_checkpoint=${XVGGT_BASE_CHECKPOINT:-/home/da625117/CrossView3D/checkpoints/vggt_1B_commercial.pt}
output_dir=${XVGGT_OUTPUT_DIR:-$default_output}
export TORCH_NCCL_TRACE_BUFFER_SIZE=2000 TORCH_NCCL_DUMP_ON_TIMEOUT=1
export TORCH_FR_DUMP_TEMP_FILE="$output_dir/nccl_${SLURM_JOB_ID}_rank_"

# Resume a requeued job from its committed checkpoint.
source_args=(--base-checkpoint "$base_checkpoint")
if [[ ${1:-} == --resume ]]; then
  source_args=(--resume)
  shift
elif [[ ${SLURM_RESTART_COUNT:-0} -gt 0 && -e "$output_dir" ]]; then
  if [[ ! -s "$output_dir/resume.pt" ]]; then
    echo "Job requeued before the first checkpoint in $output_dir. Submit with a fresh XVGGT_OUTPUT_DIR." >&2
    exit 2
  fi
  source_args=(--resume)
fi

echo "SLURM_JOB_ID=$SLURM_JOB_ID HOSTNAME=$(hostname) CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi
python - <<'PY'
import torch

devices = [torch.cuda.get_device_properties(index) for index in range(torch.cuda.device_count())]
if len(devices) != 4 or any("A100" not in device.name or device.total_memory < 80_000_000_000 for device in devices):
    raise SystemExit(f"Expected four visible 80 GB A100s. Found {devices}.")
PY

exec python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=4 --module xvggt.train \
  --megadepth-root "$megadepth_root" \
  --kitti-root "$kitti_root" \
  --metropolis-root "$metropolis_root" \
  --output-dir "$output_dir" \
  --device cuda --precision bf16 --seed 42 --workers 2 \
  --ground-image-budget 32 --max-scenes-per-rank 6 --mix-long-views \
  "${source_args[@]}" "$@" --version "$version"
