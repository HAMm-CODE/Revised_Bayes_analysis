#!/bin/bash
#SBATCH --job-name=hyy-fake
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --time=2-23:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=hyy-fake-%j.log

set -eu
cd "$SLURM_SUBMIT_DIR"
export PATH="/projappl/project_2020170/dalec-env/bin:$PATH"
test -x /projappl/project_2020170/dalec-env/bin/python
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTENSOR_FLAGS="base_compiledir=/scratch/project_2020170/$USER/revised-pytensor"
cd notebooks
python -u fit_synthetic.py
python -u plot_recovery.py
