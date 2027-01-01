"""Fit DALEC2 to measured FI-Hyy NEE. Use --check to evaluate starts without sampling."""
import argparse
import json
import os
import platform
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from priors import forest_names, lognormal, loguniform, normal, scaled_beta, uniform

data = Path(__file__).resolve().parents[1] / 'data/processed'
start_ids = [25, 606, 10, 391]
quantities = [*forest_names, 'sigma_m']
settings = dict(chains=4, cores=4, tune=2000, draws=2000, random_seed=4719,
                init='adapt_full', target_accept=0.995, nuts_sampler='pymc')
scenarios = {
    'main': dict(ids=start_ids, seed=settings['random_seed'], probit=False),
    'replicate': dict(ids=[496, 263, 70, 126], seed=4720, probit=False),
    'probit': dict(ids=start_ids, seed=4721, probit=True),
}


def load_inputs(scenario='main'):
    daily = pd.read_csv(data / 'fi_hyy_daily.csv', index_col='TIMESTAMP', parse_dates=['TIMESTAMP'])
    calibration = daily.loc['1997':'2010']
    if not calibration.index.equals(pd.date_range('1997-01-01', '2010-12-31')):
        raise ValueError('Expected 5,113 consecutive calibration dates.')
    drivers = calibration[['Tmin', 'Tmax', 'radiation', 'CO2_F_MDS', 'DOY']]
    if not np.isfinite(drivers).all().all():
        raise ValueError('Missing or non-finite weather driver.')
    mask = calibration.calibration_mask
    eligible = (calibration.NEE_VUT_REF.notna() & (calibration.NEE_VUT_REF_QC >= 0.75)
                & calibration.NEE_VUT_REF_RANDUNC.notna())
    if not mask.equals(eligible) or mask.sum() != 4413 or calibration.validation_mask.any():
        raise ValueError('Unexpected FI-Hyy calibration or validation mask.')
    nee = calibration.loc[mask, 'NEE_VUT_REF']

    # These are prior draws used only to initialise NUTS.
    ids = scenarios[scenario]['ids']
    if scenario == 'replicate':
        source = data / 'prior_checks_revised/draws.csv'
        if not source.exists():
            source = data / 'replicate_starts.csv'
        starts = pd.read_csv(source, index_col='draw',
                             float_precision='round_trip').loc[ids, forest_names]
    else:
        starts = pd.read_csv(data / 'synthetic/six_4360802/starts.csv', index_col='draw')
    if (starts.index.tolist() != ids or list(starts) != forest_names
            or not np.isfinite(starts).all().all()):
        raise ValueError('Check the four starting forests and their 25 input values.')
    return calibration, nee, starts


def initial_values(starts, *, probit=False):
    # Supply PyMC's free variables in their original units. PyMC initialises sigma_m.
    points = []
    for _, row in starts.iterrows():
        values = {k: float(row[k]) for k in [*lognormal, *normal, *uniform]}
        if probit:
            for name, (low, high) in uniform.items():
                u = (values.pop(name) - low) / (high - low)
                values['z_' + name] = NormalDist().inv_cdf(u)
        values.update({'log_' + k: np.log(row[k]) for k in loguniform})
        for k, (low, high, _, _) in scaled_beta.items():
            values['unit_' + k] = (row[k] - low) / (high - low)
        points.append(values)
    return points


def check_starts(model, points, ids=start_ids, seed=settings['random_seed']):
    from pymc.initial_point import make_initial_point_fn

    # Sum in NumPy so the check works even with PyTensor's Python-only backend.
    logp = model.compile_logp(sum=False)
    for draw_id, values in zip(ids, points, strict=True):
        point = make_initial_point_fn(model=model, overrides=values)(seed)
        value = sum(float(np.sum(term)) for term in logp(point))
        if not np.isfinite(value):
            raise ValueError(f'Non-finite log density at starting forest {draw_id}.')
        print(f'Start {draw_id}  log density {value:.3f}', flush=True)


def backup_callback(out, tune, draws):
    """Save complete batches from the PyMC trace, on the forest scale, after tuning."""
    def progress(trace, draw):
        step = draw.draw_idx + 1
        if step == 1 or step % 50 == 0:
            print(datetime.now(), 'chain', draw.chain, 'iteration', step, flush=True)
        if draw.tuning:
            return
        kept = step - tune
        if kept % 50 and kept != draws:
            return
        first = ((kept - 1) // 50) * 50
        rows = []
        for i in range(first, kept):
            point = trace.point(tune + i)
            rows.append({'draw': i + 1, **{k: float(point[k]) for k in quantities}})
        path = out / f'partial_chain_{draw.chain}.csv'
        pd.DataFrame(rows).to_csv(path, mode='a', header=first == 0, index=False)
    return progress


def fit_model(model, points, out, options):
    import pymc as pm

    with model:
        fit = pm.sample(**options, initvals=points, progressbar=False,
                        callback=backup_callback(out, options['tune'], options['draws']),
                        compute_convergence_checks=False)
    samples = {k: fit.posterior[k].values for k in quantities}
    stats = {k: fit.sample_stats[k].values for k in fit.sample_stats.data_vars}
    np.savez_compressed(out / 'posterior.npz', **samples)
    np.savez_compressed(out / 'sampler.npz', **stats)
    print('Saved posterior and sampler diagnostics in', out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Check inputs and four log densities only')
    mode.add_argument('--sample', action='store_true', help='Run the full fit inside a Slurm job')
    parser.add_argument('--scenario', choices=scenarios, default='main')
    args = parser.parse_args()
    job = os.getenv('SLURM_JOB_ID')
    if args.sample and not job:
        parser.error('Submit jobs/fit_real.sh on Roihu. Use --check for local validation.')

    from bayesian_model import build_model

    spec = scenarios[args.scenario]
    options = dict(settings, random_seed=spec['seed'])
    calibration, nee, starts = load_inputs(args.scenario)
    print('Scenario', args.scenario, 'seed', spec['seed'], 'starting draws', spec['ids'])
    print(len(calibration), 'simulation days,', len(nee), 'observed NEE values')
    model = build_model(calibration, nee, probit=spec['probit'])
    points = initial_values(starts, probit=spec['probit'])
    check_starts(model, points, spec['ids'], spec['seed'])
    if args.sample:
        out = data / 'real_fit' / job
        out.mkdir(parents=True, exist_ok=False)
        packages = ['numpy', 'pandas', 'scipy', 'pymc', 'pytensor', 'arviz-stats', 'matplotlib']
        metadata = dict(job=job, project=os.getenv('SLURM_JOB_ACCOUNT'), **options,
                        scenario=args.scenario, probit=spec['probit'],
                        array_job=os.getenv('SLURM_ARRAY_JOB_ID'), task=os.getenv('SLURM_ARRAY_TASK_ID'),
                        starting_draws=spec['ids'], python=platform.python_version(),
                        versions={p: version(p) for p in packages}, response=nee.name,
                        period=['1997-01-01', '2010-12-31'], days=len(calibration),
                        observations=len(nee), sigma_m_start='PyMC default')
        (out / 'run_settings.json').write_text(json.dumps(metadata, indent=2), encoding='utf8')
        starts.to_csv(out / 'starts.csv')
        fit_model(model, points, out, options)
