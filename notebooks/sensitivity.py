"""Morris screening on the independent revised prior quantiles, before R_s weighting."""
from pathlib import Path
import numpy as np
import pandas as pd
import pytensor
import pytensor.tensor as pt
from scipy.stats import beta, norm
from dalec import forward, pool_names
from priors import forest_names, lognormal, loguniform, scaled_beta, normal, uniform


def design(n_paths=40, seed=2026):
    """Eight equally spaced quantiles, with one half-probability step per input."""
    rng = np.random.default_rng(seed)
    k = len(forest_names)
    paths = np.empty((n_paths, k + 1, k))
    for path in paths:
        # Midpoints avoid infinite normal and log-normal endpoints.
        path[0] = (rng.integers(0, 8, k) + 0.5) / 8
        for step, j in enumerate(rng.permutation(k), 1):
            path[step] = path[step - 1]
            path[step, j] += 0.5 if path[step, j] < 0.5 else -0.5
    return paths


def prior_values(paths):
    """Convert probabilities to the same physical units as notebook 04."""
    q = pd.DataFrame(paths.reshape(-1, len(forest_names)), columns=forest_names)
    x = pd.DataFrame(index=q.index)
    for name, (median, sd) in lognormal.items():
        x[name] = median * np.exp(sd * norm.ppf(q[name]))
    for name, (lo, hi) in loguniform.items():
        x[name] = lo * (hi / lo) ** q[name]
    for name, (lo, hi, a, b) in scaled_beta.items():
        x[name] = lo + (hi - lo) * beta.ppf(q[name], a, b)
    for name, (mean, sd) in normal.items():
        x[name] = mean + sd * norm.ppf(q[name])
    for name, (lo, hi) in uniform.items():
        x[name] = lo + (hi - lo) * q[name]
    assert list(x) == forest_names and (x.cr_fall > 0).all()
    return x


def run(n_paths=40):
    folder = Path('../data/processed')
    out = folder / 'sensitivity'
    out.mkdir(exist_ok=True)
    columns = ['TIMESTAMP', 'Tmin', 'Tmax', 'radiation', 'CO2_F_MDS', 'DOY']
    data = pd.read_csv(folder / 'fi_hyy_daily.csv', usecols=columns,
                       index_col='TIMESTAMP', parse_dates=['TIMESTAMP']).loc['1997':'2010']
    assert data.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
    assert np.isfinite(data.to_numpy()).all()
    paths = design(n_paths)
    x = prior_values(paths)
    width = len(forest_names) + 1
    x.assign(path=x.index // width, step=x.index % width).to_csv(out / 'design.csv', index=False)
    print(n_paths, 'paths,', len(x), 'simulations,', len(data), 'days, seed 2026')

    inputs = {name: pt.dvector(name) for name in forest_names}
    graph = forward(data, inputs)
    simulate = pytensor.function(list(inputs.values()), list(graph.values()))
    rows = []
    # Each batch contains whole paths. Compare neighbours only within a path.
    for start in range(0, n_paths, 10):
        batch = x.iloc[start * width:(start + 10) * width]
        stocks, lai, gpp, ra, rh, nee = simulate(*batch.to_numpy().T)
        initial = batch[[p + '_0' for p in pool_names]].sum(axis=1).to_numpy()
        change = np.diff(stocks.sum(axis=1), axis=0, prepend=initial[None, :])
        for a in [stocks, lai, gpp, ra, rh, nee]:
            assert np.isfinite(a).all(), f'Nonfinite output in batch starting at path {start}'
        assert min(a.min() for a in [stocks, gpp, ra, rh]) >= 0, f'Negative stock or gross flux at batch {start}'
        assert np.max(np.abs(change + nee)) < 1e-8, f'Carbon imbalance at batch {start}'
        outputs = {'NEE': nee, 'GPP': gpp, 'RECO': ra + rh}
        outputs.update({name: stocks[:, j, :] for j, name in enumerate(pool_names)})
        for i, path in enumerate(paths[start:start + 10]):
            for step, delta in enumerate(np.diff(path, axis=0)):
                j, = np.flatnonzero(delta)
                col = i * width + step
                for name, values in outputs.items():
                    effect = (values[:, col + 1] - values[:, col]) / delta[j]
                    rows.append((start + i, forest_names[j], name,
                                 np.abs(effect).mean(), effect.mean()))
        print('Completed paths:', min(start + 10, n_paths))

    effects = pd.DataFrame(rows, columns=['path', 'input', 'output', 'mean_abs', 'mean_signed'])
    effects.to_csv(out / 'effects.csv', index=False)
    stats = effects.groupby(['output', 'input']).agg(
        paths=('path', 'nunique'), mu_star=('mean_abs', 'mean'),
        sd_across_paths=('mean_abs', 'std'), mean_signed=('mean_signed', 'mean')
    ).reset_index()
    assert (stats.paths == n_paths).all() and len(stats) == len(outputs) * len(forest_names)
    stats['rank'] = stats.groupby('output').mu_star.rank(method='min', ascending=False)
    stats = stats.sort_values(['output', 'rank'])
    stats.to_csv(out / 'ranking.csv', index=False)
    print(stats.groupby('output').head(3).to_string(index=False))


if __name__ == '__main__':
    run()
