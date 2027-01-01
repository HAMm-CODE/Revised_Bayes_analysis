"""Generate six paired synthetic tests from revised prior job 4360802, task 1."""
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np
import pandas as pd
import pytensor

from dalec import forward, pool_names
from priors import forest_names, model_error_scale

folder = Path(__file__).resolve().parents[1] / 'data/processed'
checks = folder / 'prior_checks_revised'
draws = pd.read_csv(checks / 'draws.csv', index_col='draw', float_precision='round_trip')
flags = pd.read_csv(checks / 'warnings.csv', index_col='draw')
annual = pd.read_csv(checks / 'annual.csv')
means = annual[annual.year <= 2007].groupby('draw')[['GPP', 'Reco', 'NEE']].mean()
assert len(draws) == 1000 and not draws.failed.any()
assert draws.index.equals(flags.index) and draws.index.equals(means.index)

# Keep all stock and seasonal screens and the NEE benchmark in every case.
eligible = ~flags.drop(columns=['GPP_outside_range', 'Reco_outside_range']).any(axis=1)
anchors = flags.index[~flags.any(axis=1)]
assert list(anchors) == [635, 908]
cases = []
for anchor in anchors:
    distance = (means.NEE - means.loc[anchor, 'NEE']).abs()
    low = distance[eligible & (means.GPP < 952)].idxmin()
    high = distance[eligible & (means.GPP > 1104)].idxmin()
    cases.extend([(anchor, 'reference', anchor), (anchor, 'lower', low), (anchor, 'higher', high)])

plan = pd.DataFrame(cases, columns=['anchor', 'scenario', 'draw']).join(means, on='draw')
plan.index = pd.RangeIndex(1, 7, name='task')
assert plan.draw.is_unique
print(plan.round(2))
truth = draws.loc[plan.draw, forest_names]
# Spread the four chains across productivity levels. These bins only select starts.
other = means[eligible].drop(index=plan.draw)
bins = pd.cut(other.GPP, [0, 952, 1500, 2000, np.inf], labels=False)
ids = other.groupby(bins).sample(1, random_state=9047).index
starts = draws.loc[ids, forest_names]
assert len(starts) == 4 and not starts.index.isin(plan.draw).any()
print('Independent starting draws:', starts.index.tolist())

columns = ['TIMESTAMP', 'Tmin', 'Tmax', 'radiation', 'CO2_F_MDS', 'DOY',
           'calibration_mask', 'NEE_VUT_REF_RANDUNC']
daily = pd.read_csv(folder / 'fi_hyy_daily.csv', usecols=columns, index_col='TIMESTAMP',
                    parse_dates=['TIMESTAMP']).loc['1997':'2010']
assert daily.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
randunc = daily.loc[daily.calibration_mask, 'NEE_VUT_REF_RANDUNC']
assert len(randunc) == 4413 and (randunc > 0).all() and np.isfinite(randunc).all()
sigma = model_error_scale * NormalDist().inv_cdf(0.75)
noise = np.random.default_rng(2026).normal(0, np.sqrt(randunc.to_numpy()**2 + sigma**2))

graph = forward(daily, {name: truth[name].to_numpy() for name in forest_names})
mode = pytensor.compile.mode.Mode(linker='py', optimizer=None)
stocks, lai, gpp, ra, rh, nee = pytensor.function([], list(graph.values()), mode=mode)()
initial = truth[[name + '_0' for name in pool_names]].sum(axis=1).to_numpy()
change = np.diff(stocks.sum(axis=1), axis=0, prepend=initial[None, :])
assert (stocks >= 0).all() and np.max(np.abs(change + nee)) < 1e-8

out = folder / 'synthetic' / 'six_4360802'
out.mkdir(parents=True, exist_ok=True)
plan.to_csv(out / 'plan.csv')
starts.to_csv(out / 'starts.csv')
for i, draw in enumerate(plan.draw):
    hidden = pd.DataFrame(stocks[:, :, i], index=daily.index, columns=pool_names)
    hidden = hidden.assign(LAI=lai[:, i], GPP=gpp[:, i], Ra=ra[:, i], Rh=rh[:, i],
                           Reco=ra[:, i] + rh[:, i], NEE=nee[:, i])
    assert np.isfinite(hidden.to_numpy()).all()
    yearly = hidden[means.columns].groupby(hidden.index.year).sum()
    expected = annual[annual.draw == draw].set_index('year')[means.columns]
    np.testing.assert_allclose(yearly, expected, rtol=1e-8, atol=1e-7)
    fake = (hidden.loc[randunc.index, 'NEE'] + noise).rename('fake_nee')
    case = out / f'draw_{draw}'
    case.mkdir(exist_ok=True)
    fake.to_csv(case / 'observations.csv')
    known = truth.loc[draw].copy()
    known['sigma_m'] = sigma
    known.rename('value').to_csv(case / 'parameters.csv')
    hidden.to_csv(case / 'daily_truth.csv')
    print('Verified 14 annual flux totals and saved', len(fake), 'observations for draw', draw)

# Package only calibration drivers, error scales and synthetic data for this fit.
root = folder.parents[1]
scripts = ['jobs/fit_six.sh', 'requirements.txt', 'notebooks/fit_synthetic.py',
           'notebooks/plot_recovery.py', 'notebooks/bayesian_model.py',
           'notebooks/priors.py', 'notebooks/dalec.py', 'notebooks/foliage_edc.py']
with ZipFile(folder / 'six_4360802.zip', 'w', ZIP_DEFLATED) as archive:
    for name in scripts:
        archive.writestr(name, (root / name).read_bytes().replace(b'\r\n', b'\n'))
    archive.writestr('data/processed/fi_hyy_daily.csv', daily.to_csv())
    for path in [out / 'plan.csv', out / 'starts.csv']:
        archive.write(path, path.relative_to(root))
    for draw in plan.draw:
        for name in ['parameters.csv', 'observations.csv', 'daily_truth.csv']:
            path = out / f'draw_{draw}' / name
            archive.write(path, path.relative_to(root))
