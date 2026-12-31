#!/usr/bin/env bash
#SBATCH --job-name=binding
#SBATCH --array=0-31%4
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=binding-%A-%a.log
set -euo pipefail

# Submit from Studio/Binding/Cluster with a Python environment active.
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python study.py worker --block "${SLURM_ARRAY_TASK_ID:?}" --device "${DEVICE:-cpu}" --out "${RESULTS:?}"
