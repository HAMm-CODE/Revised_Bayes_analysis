"""Baseline priors for the FI-Hyy DALEC2 model, before ecological checks."""

import math

# (median, log-scale SD), in g C/m². The spread is a modelling choice.
# Ilvesniemi et al. (2009), Tables 3 and 4, using 50% carbon in dry biomass.
lognormal = {
    'fol_0': (260, 0.30),
    'roo_0': (238, 0.30),
    'woo_0': (4610, 0.30),
}

# (lower, upper) from Bloom & Williams (2015), Table 1.
# Equal probability per decade is our choice. Pools are in g C/m².
# Rates are per day. Litter and soil rates refer to 0 °C.
loguniform = {
    'lab_0': (20, 2000),
    'lit_0': (20, 2000),
    'som_0': (100, 200000),
    'theta_roo': (1e-4, 1e-2),
    'theta_woo': (2.5e-5, 1e-3),
    'theta_lit': (1e-4, 1e-2),
    'theta_som': (1e-7, 1e-3),
    'theta_min': (1e-5, 1e-2),
}

uniform = {
    # Bloom & Williams (2015), Table 1
    'f_auto': (0.30, 0.70),
    'temperature_exponent': (0.018, 0.08),
    'c_lf': (0.125, 1.0),
    'd_onset': (1, 365),
    'cr_onset': (10, 100),
    'd_fall': (1, 365),
    'cr_fall': (20, 150),
    'lma': (10, 400),
    # CARDAMOM PARS_INFO_400.c. Each fraction uses the remaining carbon.
    'frac_fol': (0.01, 0.50),
    'frac_lab': (0.01, 0.50),
    'frac_roo': (0.01, 1.0),
    'ceff': (5, 50),
    # CARDAMOM PARS_INFO_831.c, converted from K to °C
    'shutdown': (-15, 0),
    'full': (0, 15),
}

# Separate from the forest model. Scale in g C/m²/day from the earlier analysis.
model_error_scale = 1.0


def build_priors():
    """Call inside a PyMC model. Pass the first output to forward()."""
    import pymc as pm

    parameters = {}
    for name, (median, sd_log) in lognormal.items():
        parameters[name] = pm.LogNormal(name, mu=math.log(median), sigma=sd_log)

    for name, (low, high) in loguniform.items():
        log_value = pm.Uniform('log_' + name, lower=math.log(low), upper=math.log(high))
        parameters[name] = pm.Deterministic(name, pm.math.exp(log_value))

    for name, (low, high) in uniform.items():
        parameters[name] = pm.Uniform(name, lower=low, upper=high)

    sigma_m = pm.HalfNormal('sigma_m', sigma=model_error_scale)
    return parameters, sigma_m
