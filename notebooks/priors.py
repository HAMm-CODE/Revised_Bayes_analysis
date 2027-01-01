"""Baseline priors for the FI-Hyy DALEC2 model, before ecological checks."""

import math


def lognormal_from_range(low, high):
    """Treat low and high as the approximate 2.5% and 97.5% quantiles."""
    median = math.sqrt(low * high)
    sd_log = math.log(high / low) / (2 * 1.96)
    return median, sd_log


# (median, log-scale SD). Stocks are in g C/m² and rates in day⁻¹.
# The spread is a modelling choice.
# Ilvesniemi et al. (2009), Fig. 2 and Tables 2–4, using 50% carbon in dry biomass.
# Wood approximates Jan 1997: 1996–97 tree C less foliage, rounded to 3500.
lognormal = {
    'fol_0': (260, 0.40),
    'roo_0': (238, 0.40),
    'woo_0': (3500, 0.40),
    # Approximate soil C from Ilvesniemi et al. (2009), p. 741.
    # The sampled soil profile and DALEC2's soil plus woody debris differ.
    'som_0': (6500, 0.40),
    # Ding et al. (2021), MT, Tables 3 and 4. Combined pine and understorey
    # litter input divided by inferred biomass, in daily units (notebook 04).
    'theta_roo': (0.001325, 0.40),
    # Bloom & Williams (2015), Table 1. We chose the log-normal shape.
    'theta_woo': lognormal_from_range(2.5e-5, 1e-3),
    # Litter respiration at 0 °C. Transfer to soil is separate (theta_min).
    'theta_lit': lognormal_from_range(1e-4, 1e-2),
    # Soil organic matter respiration at 0 °C.
    'theta_som': lognormal_from_range(1e-7, 1e-3),
    # Litter transfer to soil at 0 °C.
    'theta_min': lognormal_from_range(1e-5, 1e-2),
    # g C per m² of leaf area, using half the total needle surface (notebook 04).
    'lma': (130, 0.40),
    # Canopy efficiency. Bloom et al. (2016) centre, wider log-scale SD.
    'ceff': (17.5, 0.40),
}

# (lower, upper) from Bloom & Williams (2015), Table 1.
# Equal probability per decade is our choice. Pools are in g C/m².
loguniform = {
    'lab_0': (20, 2000),
    'lit_0': (20, 2000),
}

# (lower, upper, alpha, beta). We chose the shapes in notebook 04.
scaled_beta = {
    # Fraction of GPP respired, Bloom & Williams (2015), Table 1.
    'f_auto': (0.30, 0.70, 1.5, 1.5),
    # CARDAMOM PARS_INFO_400.c. Each fraction uses the remaining carbon.
    'frac_fol': (0.01, 0.50, 1.5, 1.5),
    'frac_lab': (0.01, 0.50, 1.5, 1.5),
    'frac_roo': (0.01, 1.0, 1.5, 1.5),
    # Annual leaf loss fraction. Bloom & Williams (2015), Table 1 bounds.
    'c_lf': (0.125, 1.0, 2, 5),
}

# (mean, SD) in days. The first two are dates and cr_fall is a duration.
normal = {
    'd_onset': (165, 25),
    'd_fall': (260, 20),
    'cr_fall': (70, 20),
}

uniform = {
    # Bloom & Williams (2015), Table 1
    'temperature_exponent': (0.018, 0.08),
    'cr_onset': (10, 100),
    # CARDAMOM PARS_INFO_831.c, converted from K to °C
    'shutdown': (-15, 0),
    'full': (0, 15),
}

forest_names = [*lognormal, *loguniform, *scaled_beta, *normal, *uniform]

# Separate from the forest model. Scale in g C/m²/day from the earlier analysis.
model_error_scale = 1.0


def build_priors(*, probit=False):
    """Call inside a PyMC model. Pass the first output to forward()."""
    import pymc as pm

    parameters = {}
    for name, (median, sd_log) in lognormal.items():
        parameters[name] = pm.LogNormal(name, mu=math.log(median), sigma=sd_log)

    for name, (low, high) in loguniform.items():
        log_value = pm.Uniform('log_' + name, lower=math.log(low), upper=math.log(high))
        parameters[name] = pm.Deterministic(name, pm.math.exp(log_value))

    for name, (low, high, alpha, beta) in scaled_beta.items():
        unit = pm.Beta('unit_' + name, alpha=alpha, beta=beta)
        parameters[name] = pm.Deterministic(name, low + (high - low) * unit)

    for name, (mean, sd) in normal.items():
        parameters[name] = pm.Normal(name, mu=mean, sigma=sd)

    for name, (low, high) in uniform.items():
        if probit:
            # Phi(Z) has a uniform distribution for Z ~ Normal(0, 1).
            import pytensor.tensor as pt
            z = pm.Normal('z_' + name, mu=0, sigma=1)
            unit = 0.5 * pt.erfc(-z / pt.constant(math.sqrt(2), dtype='float64'))
            parameters[name] = pm.Deterministic(name, low + (high - low) * unit)
        else:
            parameters[name] = pm.Uniform(name, lower=low, upper=high)

    sigma_m = pm.HalfNormal('sigma_m', sigma=model_error_scale)
    return parameters, sigma_m
