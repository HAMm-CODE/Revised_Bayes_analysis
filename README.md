# Revised Bayesian Analysis

## FI-Hyy data exploration

Open the project folder in VS Code. In `notebooks/01_data_exploration.ipynb`,
choose **Select Kernel → Python Environments → .venv**. Run the cells from
the notebook directory so that `../data/raw/` resolves correctly.

To recreate the environment on Windows with Python 3.13, run these commands
from the project root in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Running the forward check on CSC Roihu

The working directory is `/scratch/project_2020170/revised_bayesian_analysis`.
The fixed example uses the existing environment at
`/projappl/project_2020170/dalec-env/bin/python`. Keep a local copy of the
project and results because scratch is temporary.

From the extracted project root on Roihu, submit the check to a compute node.

```bash
sbatch jobs/check_forward.sh
```

Read `hyy-check-<job_id>.log` for the software versions, carbon balance and
comparison with the local fixed example. This check uses the candidate
medians from notebook 03. If the example changes, review the reference
values in `jobs/package_roihu.py` before rebuilding.

To rebuild locally, save notebook 03 and run
`python jobs/package_roihu.py` from the project root. Upload
`data/processed/fi_hyy_roihu.zip` to a new folder on Roihu and extract it
with `unzip -n fi_hyy_roihu.zip`. The archive contains the notebook,
generated check script, batch script, local package list and daily CSV.
Only notebooks 01 and 02 need the raw FLUXNET files.

## Prior predictive checks

Save notebooks 03 and 05 before rebuilding with `python jobs/package_roihu.py`.
This also regenerates `notebooks/dalec.py` from 03 and the batch job from 05.
Edit the notebooks to change the equations or checks. From the Roihu project
root, run `sbatch notebooks/check_priors.sh` once, or run notebook 05 on a
compute node. The job log is `hyy-priors-<job_id>.log`. Copy the four CSVs in
`data/processed/prior_checks/` before rerunning because the names are reused.
Check numerical failures before interpreting the ecological warnings.
