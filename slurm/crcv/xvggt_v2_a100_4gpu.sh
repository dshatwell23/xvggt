#!/bin/bash
#SBATCH --job-name=xvggt_v2_a100_4gpu
#SBATCH --output=slurm/logs/%j_xvggt_v2_a100_4gpu.out
#SBATCH -c 16
#SBATCH --mem=144G
#SBATCH --gres=gpu:4
#SBATCH -p gpu
#SBATCH -C "gmem80"

exec bash "${SLURM_SUBMIT_DIR:-$PWD}/slurm/crcv/train_4gpu.sh" v2 "$@"
