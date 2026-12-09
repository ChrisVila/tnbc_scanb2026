#!/bin/bash
#SBATCH -J tfm_tutoriales
#SBATCH -t 00:30:00
#SBATCH -c 32
#SBATCH --mem=32G
#SBATCH --gres=gpu:a100
#SBATCH -o %x_%j.log

# Ejecuta los notebooks de los tutoriales del #27 en una A100 y guarda sus
# resultados dentro de los propios notebooks. Se lanza desde la raíz del repo:
#   sbatch tfm/src/tutorials.sbatch

set -eo pipefail
export HDF5_USE_FILE_LOCKING=FALSE

module load cesga/2025 miniconda3/26.1.1-1
source activate tfm

cd "$SLURM_SUBMIT_DIR"
nvidia-smi --query-gpu=name,driver_version --format=csv
for nb in tfm/docs/tutorial_deepsurv_pycox.ipynb tfm/docs/tutorial_scikit_survival.ipynb; do
    jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=1800 "$nb"
done
