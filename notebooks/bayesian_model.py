"""The same calibration model for observed and synthetic daily NEE."""
import numpy as np
import pymc as pm
import pytensor.tensor as pt

from priors import build_priors
from foliage_edc import constrained_forward


def build_model(calibration, nee, *, probit=False):
    """Supply NEE as a dated Series for the selected observation days."""
    days = np.flatnonzero(calibration['calibration_mask'].to_numpy())
    observations = calibration.iloc[days]
    if not nee.index.equals(observations.index):
        raise ValueError('NEE dates must match the selected calibration dates in order.')

    randunc = observations['NEE_VUT_REF_RANDUNC'].to_numpy()
    if not np.isfinite(nee).all() or not np.isfinite(randunc).all() or (randunc <= 0).any():
        raise ValueError('Check for missing NEE or invalid daily random uncertainty.')

    with pm.Model(coords={'date': observations.index}) as model:
        parameters, sigma_m = build_priors(probit=probit)
        graph = constrained_forward(calibration, parameters)
        predicted = graph['NEE'][days]
        sigma = pt.sqrt(randunc**2 + sigma_m**2)
        pm.Normal('nee', mu=predicted, sigma=sigma, observed=nee.to_numpy(), dims='date')

    return model
