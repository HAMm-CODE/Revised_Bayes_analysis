#!/bin/bash
#SBATCH --job-name=hyy-compare
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --time=00:10:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=4G
#SBATCH --output=compare-six-%j.log

set -eu
cd "$SLURM_SUBMIT_DIR"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
/projappl/project_2020170/dalec-env/bin/python -u - "$1" <<'PY'
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd

array = int(sys.argv[1])
base = Path('data/processed')
plan = base / 'synthetic/six_4360802/plan.csv'
cases = pd.read_csv(plan, index_col='task')
files = [plan]
rows = []
for task, case in cases.iterrows():
    log = Path(f'hyy-six-{array}-{task}.log')
    row = dict(task=task, status='incomplete')
    rows.append(row)
    if not log.exists():
        continue
    files.append(log)
    lines = log.read_text(errors='replace').splitlines()
    if not lines or not lines[0].startswith(f'Array {array} task {task} job '):
        continue
    job = int(lines[0].split()[-1])
    row['job'] = str(job)
    folder = base / 'recovery' / str(job)
    files.extend(p for p in folder.glob('*') if p.is_file())
    try:
        assert int((folder / 'draw_id.txt').read_text()) == case.draw
        summary = pd.read_csv(folder / 'recovery.csv', index_col='parameter')
        assert len(summary) == 26 and summary.index.is_unique
        with np.load(folder / 'sampler.npz') as stats:
            assert stats['diverging'].shape == (4, 1000)
            row['divergences'] = int(stats['diverging'].sum())
            if 'reached_max_treedepth' in stats:
                row['max_depth_hits'] = int(stats['reached_max_treedepth'].sum())
        assert np.isfinite(summary[['rhat', 'bulk', 'tail']].to_numpy()).all()
        row['max_rhat'] = summary.rhat.max()
        row['min_bulk'] = summary.bulk.min()
        row['min_tail'] = summary['tail'].min()
        passed = (row['divergences'] == 0 and row['max_rhat'] < 1.01
                  and min(row['min_bulk'], row['min_tail']) >= 400)
        row['status'] = 'passed' if passed else 'review'
        if passed:
            row['inside_90_of_26'] = int(summary.inside.sum())
    except (OSError, ValueError, KeyError, AssertionError) as error:
        print('Check task', task, repr(error))

result = cases.join(pd.DataFrame(rows).set_index('task'))
print(result.to_string())
csv = Path(f'convergence-{array}.csv')
result.to_csv(csv)
with ZipFile(f'recovery-{array}.zip', 'w', ZIP_DEFLATED) as z:
    for path in [csv, *files]:
        z.write(path)
PY
