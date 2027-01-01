"""Replay the passing Roihu fits. Run with python notebooks/flux_recovery.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt

from dalec import forward
from priors import forest_names

base = Path(__file__).resolve().parents[1] / 'data/processed'
cases = base / 'synthetic/six_4360802'
runs = base / 'recovery'
out = runs / 'flux_recovery_4361073'
out.mkdir(exist_ok=True)
checks = pd.read_csv(runs / 'convergence-4361073.csv')
passing = checks.query("status == 'passed'")
daily = pd.read_csv(base / 'fi_hyy_daily.csv', index_col=0, parse_dates=[0]).loc['1997':'2010']
assert daily.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
assert daily.calibration_mask.sum() == 4413

# Preserve joint draws and simulate latent fluxes. No observation noise is added.
parameters = {name: pt.dvector(name) for name in forest_names}
model = forward(daily, parameters)
mode = pytensor.compile.mode.Mode(linker='py', optimizer=None)
simulate = pytensor.function(list(parameters.values()),
    [model['GPP'], model['Ra'] + model['Rh'], model['NEE']], mode=mode)
fluxes = ['GPP', 'Reco', 'NEE']


def describe(truth, samples):
    low, median, high = np.quantile(samples, [0.05, 0.5, 0.95], axis=1)
    return pd.DataFrame(dict(truth=truth, mean=samples.mean(axis=1),
                             q05=low, median=median, q95=high))


rows = []
for run in passing.itertuples():
    case = cases / f'draw_{run.draw}'
    fit = runs / str(run.job)
    assert int((fit / 'draw_id.txt').read_text()) == run.draw
    truth = pd.read_csv(case / 'daily_truth.csv', index_col=0, parse_dates=[0])[fluxes]
    assert truth.index.equals(daily.index)

    # Check the model, dates and flux definitions against the saved generating run.
    params = pd.read_csv(case / 'parameters.csv', index_col=0).value
    replay = simulate(*[np.array([params[k]]) for k in forest_names])
    np.testing.assert_allclose(np.column_stack(replay), truth, rtol=1e-8, atol=1e-8)
    with np.load(fit / 'posterior.npz') as posterior:
        draws = [posterior[k].reshape(-1) for k in forest_names]
    assert all(len(x) == 4000 for x in draws)
    estimates = np.empty((3, len(truth), 4000))
    for start in range(0, 4000, 500):
        batch = simulate(*[x[start:start+500] for x in draws])
        assert np.isfinite(batch).all() and min(batch[0].min(), batch[1].min()) >= -1e-9
        np.testing.assert_allclose(batch[1] - batch[0], batch[2], atol=1e-10)
        estimates[:, :, start:start+500] = batch
        print('Forest', run.draw, 'draws completed', start + 500, flush=True)

    # Aggregate each individual trajectory first, then take posterior quantiles.
    dates = daily.index
    years = dates.year.unique()
    year_starts = np.flatnonzero(dates.dayofyear == 1)
    annual_truth = truth.groupby(dates.year).sum()
    daily_tables, annual_tables = [], []
    for name, samples in zip(fluxes, estimates):
        day = describe(truth[name], samples)
        day['used_in_likelihood'] = daily.calibration_mask
        daily_tables.append(day)
        annual = np.add.reduceat(samples, year_starts, axis=0)
        annual_tables.append(describe(annual_truth[name], annual))
        for end in [2007, 2010]:
            keep = years <= end
            totals = annual[keep].mean(axis=0)
            target = annual_truth.loc[keep, name].mean()
            if end == 2007:
                np.testing.assert_allclose(target, getattr(run, name))
            low, median, high = np.quantile(totals, [0.05, 0.5, 0.95])
            period = day.loc[:str(end)]
            err = period['mean'] - period.truth
            inside = period.truth.between(period.q05, period.q95)
            rows.append(dict(draw=run.draw, job=run.job, flux=name, period=f'1997-{end}',
                annual_truth=target, annual_mean=totals.mean(), annual_bias=totals.mean()-target,
                annual_q05=low, annual_median=median, annual_q95=high,
                annual_inside=low <= target <= high, daily_rmse=np.sqrt((err**2).mean()),
                daily_bias=err.mean(), daily_inside_pct=100*inside.mean(),
                daily_mean_width=(period.q95-period.q05).mean()))
    pd.concat(daily_tables, keys=fluxes, names=['flux','date']).to_csv(out / f'daily_{run.draw}.csv')
    pd.concat(annual_tables, keys=fluxes, names=['flux','year']).to_csv(out / f'annual_{run.draw}.csv')
    del estimates, samples

summary = pd.DataFrame(rows)
summary.to_csv(out / 'flux_summary.csv', index=False)
print(summary.query("period == '1997-2010'").round(3).to_string(index=False))
