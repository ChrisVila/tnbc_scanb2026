#!/bin/bash
#SBATCH -J tfm_gpu_test
#SBATCH -t 00:10:00
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100
#SBATCH -o %x_%j.log

# Prueba del entorno del TFM en una A100. Se lanza desde la raíz del repo:
#   sbatch tfm/src/gpu_test.sbatch

set -eo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

module load cesga/2025 miniconda3/26.1.1-1
source activate tfm

cd "$SLURM_SUBMIT_DIR"
nvidia-smi
python tfm/src/check_env.py
