#!/bin/bash
#SBATCH -J tfm_coxnet
#SBATCH -t 02:00:00
#SBATCH -c 18
#SBATCH --mem=32G
#SBATCH -o %x_%A_%a.log

# Elastic-net Cox del #32 en el CESGA: cada tarea del array es una representación y un
# pliegue externo de la CV, o un modelo final (python tfm/src/build_coxnet.py tareas da
# la lista: 0-39 CV, 40-47 modelos finales). Se lanza desde la raíz del clon del repo,
# con el checkout del commit que se ejecuta, por ejemplo:
#   sbatch --array=5-39 tfm/src/coxnet.sbatch                                   # CV sin R1
#   sbatch --array=0-4 -t 08:00:00 --mem=64G tfm/src/coxnet.sbatch              # CV de R1
#   sbatch --array=41-47 -c 30 tfm/src/coxnet.sbatch                            # finales sin R1
#   sbatch --array=40 -c 30 -t 10:00:00 --mem=96G tfm/src/coxnet.sbatch         # final de R1
# Los recursos de la cabecera son para la CV de R2, genes variables y las redes
# barajadas: 18 cores, uno por combinación de l1_ratio (6) y pliegue interno (3). Los
# modelos finales eligen con los 5 pliegues externos (30 combinaciones), y R1 necesita
# más memoria y tiempo; se piden en la línea de sbatch.
#
# Coxnet trabaja en un solo hilo: build_coxnet.py reparte los ajustes entre procesos con
# joblib (--procesos), tantos como cores pedidos, y BLAS va con un hilo para no competir
# con ellos. Los datos se leen de $STORE (TFM_DATA_DIR), no de $LUSTRE.

set -eo pipefail
export HDF5_USE_FILE_LOCKING=FALSE
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TFM_DATA_DIR="$STORE/tfm_data/00_data"
export JOBLIB_TEMP_FOLDER="${TMPDIR:-$LUSTRE/tmp}"
mkdir -p "$JOBLIB_TEMP_FOLDER"

module load cesga/2025 miniconda3/26.1.1-1
source activate tfm

cd "$SLURM_SUBMIT_DIR"
git log -1 --format="commit %H"
python tfm/src/build_coxnet.py tarea "$SLURM_ARRAY_TASK_ID" --procesos "$SLURM_CPUS_PER_TASK"
