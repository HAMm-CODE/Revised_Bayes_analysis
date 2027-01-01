from pathlib import Path
import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
from dalec import forward
from foliage_edc import foliage_constraint
from priors import forest_names
from prior_scenarios import out

folder = Path('../data/processed')
daily = pd.read_csv(folder / 'fi_hyy_daily.csv', index_col='TIMESTAMP', parse_dates=['TIMESTAMP'])
data = daily.loc['1997':'2010']
assert data.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
draws = pd.read_csv(out / 'draws.csv', index_col='draw', float_precision='round_trip')
# Match the valid simulations that entered the ecological summaries in notebook 05.
draws = draws.loc[~draws.failed]
flags = pd.read_csv(out / 'warnings.csv', index_col='draw')
assert len(draws) and draws.index.is_unique and flags.index.equals(draws.index)
print('Valid draws for the soft foliage constraint:', len(draws))

inputs = {name: pt.dvector(name) for name in forest_names}
graph = forward(data, inputs, foliage_flows=True)
ratio, log_weight = foliage_constraint(graph, inputs['fol_0'])
minimum = graph['pools'][:, 1].min(axis=0)
# Notebook 05 gives each month equal weight, even though June has fewer days.
monthly = [graph['NEE'][np.flatnonzero(data.index.month == m)].mean(axis=0)
           for m in (6, 7, 8)]
summer_nee = sum(monthly) / 3
evaluate = pytensor.function(list(inputs.values()), [ratio, log_weight, minimum, summer_nee],
                            mode=pytensor.compile.mode.Mode(linker='py', optimizer=None))

rs, log_w, low, nee = evaluate(*draws[forest_names].to_numpy().T)
assert np.array_equal(low < 0.1 * draws.fol_0, flags.low_foliage)
assert np.array_equal(nee >= 0, flags.no_summer_uptake)
assert np.isfinite(rs).all() and (rs > 0).all()
weights = np.exp(log_w - log_w.max())
weights /= weights.sum()
print('Effective number of draws:', round(1 / (weights @ weights), 1))
print('Largest weight (%):', round(100 * weights.max(), 2))

rates = pd.DataFrame({'Baseline (%)': flags.mean() * 100,
                      'With D44 (%)': flags.T.astype(float) @ weights * 100})
details = pd.DataFrame({'foliage_rs': rs, 'log_weight': log_w, 'weight': weights}, index=draws.index)
details.to_csv(out / 'foliage_weights.csv')
rates.to_csv(out / 'foliage_comparison.csv')
print(rates.round(2))
