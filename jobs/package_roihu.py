"""Build a private archive from the saved model notebook and daily drivers."""
import json
import sys
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
notebook = Path('notebooks/03_dalec2_forward_model.ipynb')
daily = Path('data/processed/fi_hyy_daily.csv')
if sys.argv[1:] == ['--real']:
    # Package the tested model files directly, without rebuilding the older notebooks.
    import csv
    import io
    from datetime import date, timedelta

    with (root / daily).open(encoding='utf8', newline='') as source_file:
        reader = csv.DictReader(source_file)
        rows = [r for r in reader if '1997-01-01' <= r['TIMESTAMP'] <= '2010-12-31']
    dates = [(date(1997, 1, 1) + timedelta(days=i)).isoformat() for i in range(5113)]
    if ([r['TIMESTAMP'] for r in rows] != dates
            or sum(r['calibration_mask'] == 'True' for r in rows) != 4413
            or any(r['validation_mask'] != 'False' for r in rows)):
        raise ValueError('Check the calibration dates and masks before packaging.')
    table = io.StringIO()
    writer = csv.DictWriter(table, fieldnames=reader.fieldnames, lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    sys.path.insert(0, str(root / 'notebooks'))
    from fit_real import load_inputs
    _, _, replicate = load_inputs('replicate')
    files = ['jobs/fit_real.sh', 'jobs/requirements.txt', 'notebooks/fit_real.py',
             'notebooks/compare_real.py',
             'notebooks/diagnose_real.py', 'notebooks/10_real_data_calibration.ipynb',
             'notebooks/bayesian_model.py', 'notebooks/priors.py',
             'notebooks/dalec.py', 'notebooks/foliage_edc.py',
             'data/processed/synthetic/six_4360802/starts.csv']
    archive = root / daily.parent / 'fi_hyy_real.zip'
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        z.writestr(daily.as_posix(), table.getvalue())
        z.writestr('data/processed/replicate_starts.csv', replicate.to_csv(lineterminator='\n'))
        for name in files:
            z.writestr(name, (root / name).read_bytes().replace(b'\r\n', b'\n'))
    print(archive)
    sys.exit(0)

cells = json.loads((root / notebook).read_text(encoding='utf8'))['cells']
source = {cell['id']: ''.join(cell['source']) for cell in cells}
steps = ['load', 'example', 'model-0', 'model-1', 'model-2', 'model-3',
         'model-4', 'run', 'check']
script = '\n\n'.join(source[key] for key in steps)
script += """
print('PyTensor', pytensor.__version__, 'pandas', pd.__version__)
print('Daily rows', len(fluxes))
print('Final foliage', pools['fol'].iloc[-1])
print('1997 GPP', fluxes.loc['1997', 'GPP'].sum())
assert abs(pools['fol'].iloc[-1] - 0.02374) < 0.00001
assert abs(fluxes.loc['1997', 'GPP'].sum() - 944.45761) < 0.001
print('Passed the fixed example checks from notebook 03.')
"""
compile(script, 'check_forward.py', 'exec')
# Reuse the equations exactly as saved in notebook 03.
model = source['load'].split('daily =')[0] + source['example'].splitlines()[0]
model += '\n\n' + '\n\n'.join(source[f'model-{i}'] for i in range(5))
compile(model, 'dalec.py', 'exec')
model += '\n'

prior_book = Path('notebooks/05_prior_predictive_checks.ipynb')
prior_cells = json.loads((root / prior_book).read_text(encoding='utf8'))['cells']
# The final comparison is interactive and reads the saved CSVs.
prior_code = '\n\n'.join(''.join(c['source']) for c in prior_cells
                        if c['cell_type'] == 'code' and not c['id'].startswith('compare-'))
compile(prior_code, 'prior_checks.py', 'exec')
header = (root / 'jobs/check_forward.sh').read_text().split('python -u check_forward.py')[0]
header = header.replace('hyy-check', 'hyy-priors').replace('00:10:00', '02:00:00')
header = header.replace('--mem-per-cpu=4G', '--mem-per-cpu=8G')
batch = header + "python -u - <<'PYTHON'\n" + prior_code + "\nPYTHON\n"
batch += "python -u check_foliage.py\n"
(root / 'notebooks/check_priors.sh').write_text(batch, encoding='utf8', newline='\n')
if sys.argv[1:] in (['--priors-only'], ['--experiments']):
    parallel = sys.argv[1] == '--experiments'
    name = 'fi_hyy_experiments.zip' if parallel else 'fi_hyy_priors_1000.zip'
    archive = root / 'data/processed' / name
    with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
        for path in [daily, Path('requirements.txt'), prior_book, Path('notebooks/priors.py'),
                     Path('notebooks/04_prior_specification.ipynb'),
                     Path('notebooks/06_foliage_constraint.ipynb'),
                     Path('notebooks/foliage_edc.py'), Path('notebooks/check_foliage.py'),
                     Path('notebooks/prior_scenarios.py'), Path('notebooks/check_priors.sh')]:
            z.write(root / path, path.as_posix())
        z.writestr('notebooks/dalec.py', model)
        if parallel:
            for path in ['jobs/experiments.sh', 'notebooks/sensitivity.py']:
                z.writestr(path, (root / path).read_bytes().replace(b'\r\n', b'\n'))
            z.writestr('notebooks/prior_checks.py', prior_code + '\n')
    print(archive)
    sys.exit(0)

(root / 'notebooks/dalec.py').write_text(model, encoding='utf8')
archive = root / 'data/processed/fi_hyy_roihu.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
    for path in [notebook, daily, Path('requirements.txt'), Path('notebooks/priors.py'),
                 Path('notebooks/04_prior_specification.ipynb'), prior_book, Path('notebooks/prior_scenarios.py'),
                 Path('notebooks/dalec.py'), Path('notebooks/check_priors.sh'),
                 Path('notebooks/foliage_edc.py'), Path('notebooks/check_foliage.py'),
                 Path('notebooks/06_foliage_constraint.ipynb'),
                 Path('notebooks/bayesian_model.py'), Path('notebooks/07_bayesian_model.ipynb'),
                 Path('notebooks/08_synthetic_data.ipynb')]:
        z.write(root / path, path.as_posix())
    # Include existing inputs and outputs when available on the packaging machine.
    for relative in ['prior_checks/draws.csv', 'prior_checks/warnings.csv',
                     'synthetic/draw_47/observations.csv', 'synthetic/draw_47/parameters.csv',
                     'synthetic/draw_47/daily_truth.csv']:
        path = daily.parent / relative
        if (root / path).exists():
            z.write(root / path, path.as_posix())
    z.writestr('jobs/check_forward.sh', (root / 'jobs/check_forward.sh').read_text())
    z.writestr('notebooks/check_forward.py', script)
print(archive)

# Build the additional recovery archive only after generating the fake observations.
files = ['jobs/fit_synthetic.sh', 'notebooks/fit_synthetic.py',
                 'notebooks/plot_recovery.py', 'notebooks/09_synthetic_recovery.ipynb',
                 'notebooks/bayesian_model.py', 'notebooks/priors.py',
                 'notebooks/dalec.py', 'notebooks/foliage_edc.py',
                 'data/processed/fi_hyy_daily.csv', 'data/processed/prior_checks/draws.csv',
                 'data/processed/prior_checks/warnings.csv',
                 'data/processed/synthetic/draw_47/observations.csv',
                 'data/processed/synthetic/draw_47/parameters.csv']
if all((root / name).exists() for name in files):
    with ZipFile(root / 'data/processed/recovery47.zip', 'w', ZIP_DEFLATED) as z:
        for name in files:
            z.writestr(name, (root / name).read_bytes().replace(b'\r\n', b'\n'))
else:
    print('Skipped the recovery archive. It requires the inputs from notebooks 05 and 08.')
