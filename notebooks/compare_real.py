"""Compare equivalent real-NEE fits from one Slurm array without selecting a winner."""
import argparse
import json

import numpy as np
import pandas as pd

from diagnose_real import load_run, summarize
from fit_real import data, quantities, scenarios, settings


def compare(array_id, *, count=3):
    root = data / 'real_fit'
    expected = list(scenarios)[:count]
    jobs = {}
    for path in root.glob('*/run_settings.json'):
        info = json.loads(path.read_text(encoding='utf8'))
        if info.get('array_job') != str(array_id):
            continue
        name = info['scenario']
        if name not in expected or name in jobs or info['job'] != path.parent.name:
            raise ValueError(f'Unexpected or duplicate job for {name}.')
        spec = scenarios[name]
        required = dict(settings, random_seed=spec['seed'], starting_draws=spec['ids'],
                        probit=spec['probit'], task=str(expected.index(name)+1),
                        response='NEE_VUT_REF', observations=4413, days=5113,
                        period=['1997-01-01', '2010-12-31'])
        if any(info.get(k) != v for k, v in required.items()):
            raise ValueError(f'Unexpected sampler settings or calibration data for {name}.')
        jobs[name] = path.parent
    missing = set(expected) - jobs.keys()
    if missing:
        raise ValueError(f'Missing jobs for array {array_id}: {sorted(missing)}')

    tables, runs, rows = {}, [], []
    for name in expected:
        out = jobs[name]
        _, samples, div, depth = load_run(out)
        runs.append(samples)
        table = tables[name] = summarize(samples)
        rows.append(dict(scenario=name, job=out.name, divergences=int(div.sum()),
                         depth_hits=int(depth.sum()), max_rhat=table.rhat.max(),
                         min_bulk=table.bulk.min(), min_tail=table['tail'].min(),
                         flagged=int((~table.passes).sum())))

    # Keep every chain separate. Joint diagnostics can expose modes missed within a job.
    combined = {k: np.concatenate([run[k] for run in runs], axis=0) for k in quantities}
    checks = summarize(combined)[['rhat', 'bulk', 'tail', 'passes']]
    details = checks.add_prefix('joint_')
    for name, table in tables.items():
        details = details.join(table.add_prefix(name + '_'))
    report = pd.DataFrame(rows).set_index('scenario')
    dest = root / f'comparison_{array_id}'
    dest.mkdir(exist_ok=True)
    report.to_csv(dest / 'runs.csv')
    details.to_csv(dest / 'parameters.csv')
    print(report.to_string())
    print('Joint checks flagged', checks.index[~checks.passes].tolist())
    if report.divergences.any() or report.flagged.any() or not checks.passes.all():
        print('Review required. Keep all estimates provisional and investigate disagreements.')
    else:
        print('Numerical checks passed. Inspect all traces and tree depths before using the main fit.')
    return report, details


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('array_id', type=int)
    parser.add_argument('--count', type=int, choices=[2, 3], default=3)
    args = parser.parse_args()
    compare(args.array_id, count=args.count)
