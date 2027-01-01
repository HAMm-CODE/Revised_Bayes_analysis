#!/bin/bash
#SBATCH --job-name=hyy-real
#SBATCH --account=project_2023379
#SBATCH --partition=small
#SBATCH --time=2-23:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=hyy-real-%j.log

set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
case "${SLURM_ARRAY_TASK_ID:-1}" in
    1) scenario=main ;;
    2) scenario=replicate ;;
    3) scenario=probit ;;
    *) echo "Unknown real fit task" >&2; exit 2 ;;
esac
echo "Job $SLURM_JOB_ID   array ${SLURM_ARRAY_JOB_ID:-single}   scenario $scenario"
python_bin=/projappl/project_2023379/dalec-env/bin/python
test -x "$python_bin" || { echo "Missing environment at $python_bin"; exit 1; }
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTENSOR_FLAGS="base_compiledir=/scratch/project_2023379/$USER/real-$SLURM_JOB_ID"

"$python_bin" -u notebooks/fit_real.py --sample --scenario "$scenario"
"$python_bin" -u notebooks/diagnose_real.py "$SLURM_JOB_ID"
