#!/bin/bash
#SBATCH --job-name=hyy-priors
#SBATCH --account=project_2020170
#SBATCH --partition=small
#SBATCH --time=02:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem-per-cpu=8G
#SBATCH --output=hyy-priors-%j.log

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
python -u - <<'PYTHON'
from pathlib import Path
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
import pytensor.tensor as pt
from priors import build_priors
from prior_scenarios import scenario, stock_sd, vary_stocks, out
from dalec import forward, pool_names

folder = Path('../data/processed')
drivers = ['Tmin', 'Tmax', 'radiation', 'CO2_F_MDS', 'DOY']
data = pd.read_csv(folder / 'fi_hyy_daily.csv', usecols=['TIMESTAMP'] + drivers,
                   index_col='TIMESTAMP', parse_dates=['TIMESTAMP']).loc['1997':'2010']
assert data.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
assert np.isfinite(data.to_numpy()).all()
print(len(data), 'days')

with pm.Model():
    parameters, _ = build_priors()
    values = pm.draw(list(parameters.values()), draws=1000, random_seed=2026)

draws = pd.DataFrame(dict(zip(parameters, values)))
draws = vary_stocks(draws)
print(scenario, 'stock log SD', stock_sd, 'output', out)
draws.index.name = 'draw'
print(draws.shape)

inputs = {name: pt.dscalar(name) for name in draws}
graph = forward(data, inputs)
simulate = pytensor.function(list(inputs.values()), list(graph.values()))

checks, annual, monthly = [], [], []
for number, row in draws.iterrows():
    if row['cr_fall'] <= 0:
        checks.append(dict(draw=number, invalid_cr_fall=True, max_error=np.nan))
        continue
    stocks, lai, gpp, ra, rh, nee = simulate(*row.to_numpy())
    initial = row[[name + '_0' for name in pool_names]].to_numpy()
    change = np.diff(stocks.sum(axis=1), prepend=initial.sum())
    error = np.max(np.abs(change + nee))
    finite = np.isfinite(stocks).all() and np.isfinite([lai, gpp, ra, rh, nee]).all()
    failures = dict(nonfinite=not finite, negative_stock=(stocks < 0).any(),
                    negative_flux=(np.array([gpp, ra, rh]) < 0).any(),
                    imbalance=error >= 1e-8)
    checks.append(dict(draw=number, invalid_cr_fall=False, **failures, max_error=error))
    if any(failures.values()):
        continue

    pools = pd.DataFrame(stocks, index=data.index, columns=pool_names)
    flux = pd.DataFrame({'GPP': gpp, 'Reco': ra + rh, 'NEE': nee}, index=data.index)
    year = data.index.year
    totals = flux.groupby(year).sum()
    totals.index.name = 'year'
    totals[pool_names] = pools.groupby(year).mean()
    totals['min_fol'] = pools.fol.groupby(year).min()
    low = pools.fol < 0.1 * row['fol_0']
    totals['low_foliage_days'] = low.groupby(year).sum()
    annual.append(totals.assign(draw=number))
    cycle = flux.groupby(data.index.month).mean()
    monthly.append(cycle.rename_axis('month').assign(draw=number))

out.mkdir(exist_ok=True)
results = pd.DataFrame(checks).set_index('draw')
flags = results.drop(columns='max_error')
results['failed'] = flags.any(axis=1)
draws.join(results).to_csv(out / 'draws.csv')
print('Failures out of', len(draws))
print(results.drop(columns='max_error').sum())
assert annual, 'No valid draws. Inspect draws.csv before continuing.'
years = pd.concat(annual).reset_index()
months = pd.concat(monthly).reset_index()
years.to_csv(out / 'annual.csv', index=False)
months.to_csv(out / 'monthly.csv', index=False)

first = years[years.year == 1997].set_index('draw')[pool_names]
last = years[years.year == 2010].set_index('draw')[pool_names]
warnings = pd.DataFrame(index=first.index)
minimum = years.groupby('draw').min_fol.min()
warnings['low_foliage'] = minimum < 0.1 * draws.loc[first.index, 'fol_0']
warnings[pool_names] = (last <= 0.1 * first) | (last >= 10 * first)
print('2010 annual mean stocks across valid draws (g C/m²)')
print(last.quantile([0.05, 0.5, 0.95]).round(1))

gpp = months.pivot(index='draw', columns='month', values='GPP')
nee = months.pivot(index='draw', columns='month', values='NEE')
winter, spring, summer = [12, 1, 2], [3, 4, 5], [6, 7, 8]
warnings['no_spring_rise'] = gpp[spring].mean(axis=1) <= gpp[winter].mean(axis=1)
warnings['peak_outside_summer'] = ~gpp.idxmax(axis=1).isin(summer)
warnings['no_summer_uptake'] = nee[summer].mean(axis=1) >= 0
warnings['no_winter_release'] = nee[winter].mean(axis=1) <= 0

reference = {'GPP': (952, 1104), 'Reco': (761, 898), 'NEE': (-247, -137)}
means = years[years.year <= 2007].groupby('draw')[list(reference)].mean()
print('Mean annual fluxes across valid draws')
print(means.quantile([0.05, 0.5, 0.95]).round(1))
for name, (low, high) in reference.items():
    warnings[name + '_outside_range'] = ~means[name].between(low, high)

warnings.to_csv(out / 'warnings.csv')
print('Warnings among', len(warnings), 'valid draws. Categories overlap.')
print(pd.DataFrame({'count': warnings.sum(), 'percent': (100 * warnings.mean()).round(1)}))
PYTHON
python -u check_foliage.py
