"""Rebuild the diagnostic tables and trace plots from one saved FI-Hyy job."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arviz_stats import ess, rhat
from matplotlib.backends.backend_pdf import PdfPages

from fit_real import data, quantities


def load_run(out):
    settings = json.loads((out / 'run_settings.json').read_text(encoding='utf8'))
    shape = settings['chains'], settings['draws']
    with np.load(out / 'posterior.npz') as posterior:
        samples = {k: posterior[k] for k in quantities}
    with np.load(out / 'sampler.npz') as stats:
        divergences = stats['diverging']
        depth_hits = stats['reached_max_treedepth']
    for array in [*samples.values(), divergences, depth_hits]:
        if array.shape != shape or not np.isfinite(array).all():
            raise ValueError(f'Expected finite arrays with shape {shape}. Check the job log.')

    return settings, samples, divergences, depth_hits


def summarize(samples):
    rows = []
    for name, x in samples.items():
        low, middle, high = np.quantile(x, [.05, .50, .95])
        rows.append(dict(parameter=name, mean=x.mean(), sd=x.std(ddof=1),
                         q05=low, median=middle, q95=high, rhat=float(rhat(x)),
                         bulk=float(ess(x, method='bulk')),
                         tail=float(ess(x, method='tail', prob=.05))))
    summary = pd.DataFrame(rows).set_index('parameter')
    summary['passes'] = (np.isfinite(summary[['rhat', 'bulk', 'tail']]).all(axis=1)
                         & (summary.rhat < 1.01) & (summary.bulk >= 400)
                         & (summary['tail'] >= 400))
    return summary


def diagnose(out):
    settings, samples, divergences, depth_hits = load_run(out)
    summary = summarize(samples)
    summary.to_csv(out / 'summary.csv')
    chains = pd.DataFrame({'divergences': divergences.sum(axis=1),
                           'max_depth_hits': depth_hits.sum(axis=1)})
    chains.index.name = 'chain'
    chains.to_csv(out / 'chain_diagnostics.csv')
    ok = not divergences.any() and summary.passes.all()
    status = 'Numerical checks passed' if ok else 'Review required — estimates provisional'
    status = settings.get('scenario', 'main') + ' / ' + status
    print(status)
    print(chains.to_string())
    print(summary.to_string())
    print('Inspect traces and tree depth before interpreting the posterior.')
    plot_traces(out, samples, summary, divergences, depth_hits, status)
    return summary


def plot_traces(out, samples, summary, divergences, depth_hits, status):
    groups = {
        'Initial stocks': ['lab_0', 'fol_0', 'roo_0', 'woo_0', 'lit_0', 'som_0'],
        'Turnover and transfer': ['theta_roo', 'theta_woo', 'theta_lit', 'theta_min', 'theta_som'],
        'Respiration and allocation': ['f_auto', 'frac_fol', 'frac_lab', 'frac_roo', 'temperature_exponent'],
        'Phenology': ['c_lf', 'd_onset', 'cr_onset', 'd_fall', 'cr_fall'],
        'Canopy, cold limits and error': ['lma', 'ceff', 'shutdown', 'full', 'sigma_m'],
    }
    assert sorted(sum(groups.values(), [])) == sorted(quantities)
    colors = ['#52238A', '#00836E', '#CD6610', '#3267B3']
    with PdfPages(out / 'traceplots.pdf') as pdf:
        for title, names in groups.items():
            fig, axes = plt.subplots(len(names), 1, figsize=(12, 10), sharex=True)
            fig.subplots_adjust(left=.245, right=.965, top=.856, bottom=.08, hspace=.36)
            fig.text(.035, .945, title, size=17, weight='bold', color='#52238A')
            fig.text(.035, .905, f'FI-Hyy   /   Job {out.name}   /   {status}   /   '
                     f'{int(divergences.sum())} divergences   /   {int(depth_hits.sum())} depth hits', size=10)
            for name, ax in zip(names, axes):
                row = summary.loc[name]
                y = ax.get_position().y0 + ax.get_position().height / 2
                fig.text(.035, y+.018, name, size=10, weight='bold',
                         color='#202437' if row.passes else '#AC3229')
                fig.text(.035, y-.005, f'R-hat {row.rhat:.4f}', size=9)
                fig.text(.035, y-.025, f'ESS {row.bulk:.0f} bulk / {row["tail"]:.0f} tail', size=8)
                for chain, values in enumerate(samples[name]):
                    ax.plot(np.arange(1, len(values)+1), values, color=colors[chain],
                            lw=.55, alpha=.72, label=f'Chain {chain}', rasterized=True)
                ax.spines[['top', 'right']].set_visible(False)
                ax.tick_params(labelsize=8)
                ax.ticklabel_format(axis='y', style='plain', useOffset=False)
                ax.margins(x=0)
            axes[-1].set_xlabel('Retained iteration within chain')
            fig.legend(*axes[0].get_legend_handles_labels(), loc='upper right',
                       bbox_to_anchor=(.98, .978), ncol=4, frameon=False, fontsize=9)
            pdf.savefig(fig, dpi=160)
            plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=int)
    args = parser.parse_args()
    diagnose(data / 'real_fit' / str(args.job))
