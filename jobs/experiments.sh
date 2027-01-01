#!/bin/bash
#SBATCH --job-name=hyy-experiments
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --array=1-4
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=hyy-%A-%a.log

set -eu
cd "$SLURM_SUBMIT_DIR"
python_bin=/projappl/project_2020170/dalec-env/bin/python
test -x "$python_bin" || { echo "Missing dalec-env Python"; exit 1; }
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTENSOR_FLAGS="base_compiledir=/scratch/project_2020170/$USER/revised-pytensor-$SLURM_ARRAY_TASK_ID"
case "$SLURM_ARRAY_TASK_ID" in
    1) scenario=revised ;;
    2) scenario=narrow ;;
    3) scenario=wide ;;
    4) scenario=sensitivity ;;
    *) exit 2 ;;
esac
echo "Job $SLURM_ARRAY_JOB_ID task $SLURM_ARRAY_TASK_ID: $scenario"
cd notebooks
if [ "$scenario" = sensitivity ]; then
    "$python_bin" -u sensitivity.py
else
    export FIHYY_SCENARIO="$scenario"
    "$python_bin" -u prior_checks.py
    "$python_bin" -u check_foliage.py
fi
echo "Completed $scenario"
