"""Run from notebooks. Fit only the synthetic observations, without the truth file."""
import os
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import pymc as pm
import pytensor
from bayesian_model import build_model
from priors import lognormal, loguniform, scaled_beta, normal, uniform, forest_names


def progress(trace, draw):
    step = draw.draw_idx + 1
    if step in (1, 10) or step % 50 == 0:
        print(datetime.now(), 'chain', draw.chain, 'iteration', step, flush=True)


if __name__ == '__main__':
    folder = Path('../data/processed')
    out = folder / 'recovery' / os.environ['SLURM_JOB_ID']
    out.mkdir(parents=True, exist_ok=False)
    print('PyMC', pm.__version__, 'PyTensor', pytensor.__version__, 'output', out)
    daily = pd.read_csv(folder / 'fi_hyy_daily.csv', index_col='TIMESTAMP', parse_dates=['TIMESTAMP'])
    calibration = daily.loc['1997':'2010']
    task = os.environ.get('SIX_FOREST_TASK')
    if task:
        experiment = folder / 'synthetic/six_4360802'
        plan = pd.read_csv(experiment / 'plan.csv', index_col='task', usecols=['task', 'draw'])
        draw_id = int(plan.loc[int(task), 'draw'])
        case = experiment / f'draw_{draw_id}'
        starts = pd.read_csv(experiment / 'starts.csv', index_col='draw')
        assert len(starts) == 4 and starts.index.is_unique and not starts.index.isin(plan.draw).any()
        (out / 'draw_id.txt').write_text(str(draw_id))
        tune, target = 2000, 0.995
        print('Task', task, 'synthetic draw', draw_id, 'tune', tune, 'target_accept', target)
    else:
        case = folder / 'synthetic/draw_47'
        checks = folder / 'prior_checks'
        draws = pd.read_csv(checks / 'draws.csv', index_col='draw')
        flags = pd.read_csv(checks / 'warnings.csv', index_col='draw')
        tests = ['low_foliage', 'no_spring_rise', 'peak_outside_summer',
                 'no_summer_uptake', 'no_winter_release']
        eligible = draws.loc[~flags[tests].any(axis=1) & ~draws.failed].drop(index=47, errors='ignore')
        starts = eligible.sample(4, random_state=9047)
        tune, target = 1000, 0.95
    fake = pd.read_csv(case / 'observations.csv', index_col='TIMESTAMP',
                       parse_dates=['TIMESTAMP'])['fake_nee']
    assert len(fake) == 4413 and calibration.index.equals(pd.date_range('1997-01-01', '2010-12-31'))
    model = build_model(calibration, fake)

    print('Starting draws', starts.index.tolist())
    initial = []
    for _, row in starts.iterrows():
        values = {name: float(row[name]) for name in [*lognormal, *normal, *uniform]}
        values.update({'log_' + name: np.log(row[name]) for name in loguniform})
        # Saved draws use forest units. PyMC samples each Beta on (0, 1).
        for name, (low, high, _, _) in scaled_beta.items():
            values['unit_' + name] = (row[name] - low) / (high - low)
        initial.append(values)

    with model:
        fit = pm.sample(draws=1000, tune=tune, chains=4, cores=4, random_seed=4719,
                        init='adapt_full', initvals=initial, target_accept=target,
                        nuts_sampler='pymc', progressbar=False, callback=progress,
                        compute_convergence_checks=False)

    # Save the chains before diagnostics so plotting can be repeated independently.
    names = [*forest_names, 'sigma_m']
    samples = {name: fit.posterior[name].values for name in names}
    np.savez_compressed(out / 'posterior.npz', **samples)
    stats = {k: fit.sample_stats[k].values for k in fit.sample_stats.data_vars}
    np.savez_compressed(out / 'sampler.npz', **stats)
    print('Saved', len(names), 'posterior quantities')
