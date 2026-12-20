"""Build a private archive from the saved model notebook and daily drivers."""
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

root = Path(__file__).resolve().parents[1]
notebook = Path('notebooks/03_dalec2_forward_model.ipynb')
daily = Path('data/processed/fi_hyy_daily.csv')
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
(root / 'notebooks/dalec.py').write_text(model + '\n', encoding='utf8')

prior_book = Path('notebooks/05_prior_predictive_checks.ipynb')
prior_cells = json.loads((root / prior_book).read_text(encoding='utf8'))['cells']
# The final comparison is interactive and reads the saved CSVs.
prior_code = '\n\n'.join(''.join(c['source']) for c in prior_cells
                        if c['cell_type'] == 'code' and not c['id'].startswith('compare-'))
compile(prior_code, 'prior_checks.py', 'exec')
header = (root / 'jobs/check_forward.sh').read_text().split('python -u check_forward.py')[0]
header = header.replace('hyy-check', 'hyy-priors').replace('00:10:00', '01:00:00')
batch = header + "python -u - <<'PYTHON'\n" + prior_code + "\nPYTHON\n"
(root / 'notebooks/check_priors.sh').write_text(batch, encoding='utf8', newline='\n')
archive = root / 'data/processed/fi_hyy_roihu.zip'
with ZipFile(archive, 'w', ZIP_DEFLATED) as z:
    for path in [notebook, daily, Path('requirements.txt'), Path('notebooks/priors.py'),
                 Path('notebooks/04_prior_specification.ipynb'), prior_book,
                 Path('notebooks/dalec.py'), Path('notebooks/check_priors.sh')]:
        z.write(root / path, path.as_posix())
    z.writestr('jobs/check_forward.sh', (root / 'jobs/check_forward.sh').read_text())
    z.writestr('notebooks/check_forward.py', script)
print(archive)
