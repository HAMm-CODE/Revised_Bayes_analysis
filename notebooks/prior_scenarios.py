"""Paired initial stock scenarios for notebooks 05 and 06 only."""
import os
from pathlib import Path
import numpy as np
from priors import lognormal

scenario = os.environ.get('FIHYY_SCENARIO', 'revised')
stock_sd = {'revised': 0.40, 'narrow': 0.20, 'wide': 0.60}[scenario]
out = Path('../data/processed') / f'prior_checks_{scenario}'


def vary_stocks(draws):
    """Keep the same normal quantile for each draw and each starting stock."""
    for name in ['fol_0', 'roo_0', 'woo_0', 'som_0']:
        median, original_sd = lognormal[name]
        if original_sd != stock_sd:
            z = np.log(draws[name] / median) / original_sd
            draws[name] = median * np.exp(stock_sd * z)
    return draws
