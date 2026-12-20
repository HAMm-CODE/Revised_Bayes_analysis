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

## Moving to CSC Roihu

Transfer the notebooks and requirements.txt. Copy the two FI-Hyy FLUXNET2015
FULLSET CSVs (DD and HH, 1996–2014) separately into `data/raw/`. Git excludes
that folder and the Windows environment.

Create a fresh environment on the target Roihu system using
[CSC's Python guide](https://docs.csc.fi/apps/python/). With a compatible
Python environment active, install the exploration packages from the project
root with `python -m pip install -r requirements.txt`. Verify the versions
before comparing results. This setup has only been tested on Windows.
