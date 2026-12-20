#!/bin/bash
#SBATCH --job-name=hyy-check
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --output=hyy-check-%j.log

set -eu
cd "$SLURM_SUBMIT_DIR"
export PATH="/projappl/project_2020170/dalec-env/bin:$PATH"
test -x /projappl/project_2020170/dalec-env/bin/python || {
    echo "Previous dalec-env Python missing. Check the project environment."
    exit 1
}
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTENSOR_FLAGS="base_compiledir=/scratch/project_2020170/$USER/revised-pytensor"
cd notebooks
python -u check_forward.py
