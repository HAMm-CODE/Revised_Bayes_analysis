#!/bin/bash
#SBATCH --job-name=hyy-six
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --array=1-6
#SBATCH --time=2-23:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=hyy-six-%A-%a.log

set -eu
cd "$SLURM_SUBMIT_DIR/notebooks"
python_bin=/projappl/project_2020170/dalec-env/bin/python
test -x "$python_bin"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
export PYTENSOR_FLAGS="base_compiledir=/scratch/project_2020170/$USER/six-$SLURM_JOB_ID"
export SIX_FOREST_TASK="$SLURM_ARRAY_TASK_ID"
echo "Array $SLURM_ARRAY_JOB_ID task $SIX_FOREST_TASK job $SLURM_JOB_ID"
"$python_bin" -u fit_synthetic.py
"$python_bin" -u plot_recovery.py
