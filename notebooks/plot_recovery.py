"""Compare the saved chains with the known generating values after sampling."""
from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from arviz_stats import ess, rhat
from priors import loguniform

folder = Path('../data/processed')
job = sys.argv[1] if len(sys.argv) > 1 else os.environ['SLURM_JOB_ID']
out = folder / 'recovery' / job
posterior = np.load(out / 'posterior.npz')
stats = np.load(out / 'sampler.npz')
marker = out / 'draw_id.txt'
draw_id = int(marker.read_text()) if marker.exists() else 47
experiment = folder / 'synthetic/six_4360802' if marker.exists() else folder / 'synthetic'
truth = pd.read_csv(experiment / f'draw_{draw_id}/parameters.csv', index_col=0)['value']
assert set(posterior.files) == set(truth.index)
rows = []
for name, true in truth.items():
    samples = posterior[name]
    low, middle, high = np.quantile(samples, [.05, .50, .95])
    rows.append([name, true, low, middle, high, low <= true <= high,
                 float(rhat(samples)), float(ess(samples, method='bulk')),
                 float(ess(samples, method='tail', prob=0.05))])

summary = pd.DataFrame(rows, columns=['parameter', 'truth', 'q05', 'median', 'q95',
                                      'inside', 'rhat', 'bulk', 'tail']).set_index('parameter')
summary.to_csv(out / 'recovery.csv')
div = int(stats['diverging'].sum())
if 'reached_max_treedepth' in stats:
    print('Draws at maximum tree depth:', int(stats['reached_max_treedepth'].sum()))
ok = (div == 0 and (summary.rhat < 1.01).all() and (summary[['bulk','tail']] >= 400).all().all())
status = 'Diagnostics passed' if ok else 'Check convergence before interpreting'
print(status, 'Divergences', div, 'Max R-hat', summary.rhat.max(),
      'Min ESS', summary[['bulk','tail']].min().min())
print(summary.to_string())
print('Truth inside central 90% interval:', summary.inside.sum(), 'of', len(summary))
print('Outside:', summary.index[~summary.inside].tolist())

groups = [('Initial carbon stocks', [n for n in truth.index if n.endswith('_0')]),
          ('Turnover and temperature response', [n for n in truth.index if n.startswith('theta_')] + ['temperature_exponent']),
          ('Allocation and canopy', ['f_auto', 'frac_fol', 'frac_lab', 'frac_roo', 'lma', 'ceff']),
          ('Phenology, cold limits and error', ['c_lf', 'd_onset', 'cr_onset', 'd_fall', 'cr_fall',
                                               'shutdown', 'full', 'sigma_m'])]
assert sorted(n for _, group in groups for n in group) == sorted(truth.index)
with PdfPages(out / 'posterior_recovery.pdf') as pdf:
    for page, (title, names) in enumerate(groups, 1):
        fig, axes = plt.subplots(len(names)//2, 2, figsize=(11, 10))
        fig.subplots_adjust(left=.075, right=.96, top=.846, bottom=.08, hspace=.85, wspace=.23)
        fig.text(.075, .948, title, fontsize=19, weight='bold', color='#32175b')
        fig.text(.075, .915, f'Synthetic forest {draw_id}   /   {status}   /   {div} divergences', fontsize=10)
        lines = [Line2D([], [], color=c, lw=w, ls=ls) for c,w,ls in
                 [('#614298',7,'-'),('#9bcabb',7,'-'),('#ce4118',2,'-'),('#29213c',1.5,'--')]]
        fig.legend(lines, ['Posterior', 'Central 90% interval', 'True value', 'Median'],
                   loc='upper left', bbox_to_anchor=(.07,.91), ncol=4, frameon=False)
        for ax, name in zip(axes.flat, names):
            row = summary.loc[name]
            values = posterior[name].ravel()
            if name in loguniform:
                ax.set_xscale('log')
                bins = np.geomspace(values.min(), values.max(), 36)
            else:
                bins = 35
            ax.axvspan(row.q05, row.q95, color='#d4eee5')
            ax.hist(values, bins=bins, color='#614298', alpha=.84, rwidth=.94)
            ax.axvline(row['median'], color='#29213c', ls='--', lw=1.5)
            ax.axvline(row.truth, color='#ce4118', lw=2.3)
            ax.set_title(name + ('   (log axis)' if name in loguniform else ''), loc='left', fontsize=11, weight='bold')
            ax.set_title('Inside' if row.inside else 'Outside', loc='right', fontsize=10,
                         color='#146b52' if row.inside else '#ab3513')
            ax.set_xlabel(f'True {row.truth:.4g}     90% interval [{row.q05:.4g}, {row.q95:.4g}]', fontsize=9)
            ax.set_yticks([])
            ax.spines[['left','top','right']].set_visible(False)
            ax.tick_params(labelsize=8)
        fig.text(.075, .018, 'Bar height shows draws per bin. Interval inclusion alone does not establish precision.', fontsize=9)
        pdf.savefig(fig)
        fig.savefig(out / f'posterior_{page}.png', dpi=160)
        plt.close(fig)

