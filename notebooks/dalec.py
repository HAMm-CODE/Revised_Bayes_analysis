import math
import pytensor
import pytensor.tensor as pt

# FI-Hyy latitude in degrees north
latitude = 61.8474
import pandas as pd

pool_names = ['lab', 'fol', 'roo', 'woo', 'lit', 'som']

def acm(lai, tmin, tmax, radiation, co2, doy, ceff):
    # ACM.c with the hydraulic constants from DALEC_400.c
    gc = 2.0**0.789798 / (0.37836 + 0.5 * (tmax - tmin))
    pp = lai * ceff * pt.exp(0.011136 * tmax) / gc
    qq = 4.22273 - 208.868
    b = co2 + qq - pp
    ci = (b + pt.sqrt(b**2 - 4 * (co2 * qq - pp * 4.22273))) / 2

    rad = math.pi / 180
    declination = -23.4 * rad * pt.cos(2 * math.pi * (doy + 10) / 365)
    mult = math.tan(latitude * rad) * pt.tan(declination)
    daylight = 24 * pt.arccos(pt.clip(-mult, -1, 1)) / math.pi

    light = 7.19298 * lai**2 / (lai**2 + 2.1001) * radiation
    diffusion = gc * (co2 - ci)
    total = light + diffusion
    # Avoid division by zero for a bare canopy.
    safe_total = pt.switch(total > 0, total, 1.0)
    uptake = pt.switch(total > 0, light * diffusion / safe_total, 0.0)
    return uptake * (0.0156935 * daylight + 0.0453194)

def cold_limit(tmin, shutdown, full):
    return pt.clip((tmin - shutdown) / (full - shutdown), 0.0, 1.0)

def pulse(day, peak, duration, lifespan):
    # offset.c evaluates this polynomial in log(lifespan - 1).
    x = pt.log(lifespan - 1)
    coefficients = [0.000023599784710, 0.000332730053021, 0.000901865258885,
                    -0.005437736864888, -0.020836027517787, 0.126972018064287,
                    -0.188459767342504]
    offset = 0.0
    for coefficient in coefficients:
        offset = offset * x + coefficient

    width = duration / math.sqrt(2)
    scale = 365.25 / math.pi
    shape = pt.sin((day - peak + offset * width) / scale) * scale / width
    size = pt.log(lifespan / (lifespan - 1))
    return size * pt.exp(-shape**2) / (math.sqrt(math.pi) * width)

def dalec_step(tmin, tmax, radiation, co2, doy, onset, fall, rate, cold,
               pools, lma, ceff, f_auto, frac_fol, frac_lab, frac_roo,
               theta_roo, theta_woo, theta_lit, theta_som, theta_min):
    lab, fol, roo, woo, lit, som = [pools[i] for i in range(6)]
    lai = fol / lma
    gpp = acm(lai, tmin, tmax, radiation, co2, doy, ceff) * cold

    # Each fraction applies to the carbon remaining after the previous step.
    ra = f_auto * gpp
    growth = gpp - ra
    to_fol = growth * frac_fol
    to_lab = (growth - to_fol) * frac_lab
    to_roo = (growth - to_fol - to_lab) * frac_roo
    to_woo = growth - to_fol - to_lab - to_roo

    release = lab * onset
    leaf_loss = fol * fall
    root_loss = roo * theta_roo
    wood_loss = woo * theta_woo
    rh_lit = lit * theta_lit * rate
    rh_som = som * theta_som * rate
    to_soil = lit * theta_min * rate

    updated = pt.stack([
        lab + to_lab - release,
        fol + to_fol + release - leaf_loss,
        roo + to_roo - root_loss,
        woo + to_woo - wood_loss,
        lit + leaf_loss + root_loss - rh_lit - to_soil,
        som + to_soil + wood_loss - rh_som
    ])
    rh = rh_lit + rh_som
    nee = ra + rh - gpp
    return updated, lai, gpp, ra, rh, nee, to_fol + release, leaf_loss

def forward(data, parameters, foliage_flows=False):
    p = {key: pt.as_tensor_variable(value, dtype='float64')
         for key, value in parameters.items()}
    tmin, tmax, radiation, co2, doy = [
        pt.as_tensor_variable(data[col].to_numpy(dtype='float64'))
        for col in ['Tmin', 'Tmax', 'radiation', 'CO2_F_MDS', 'DOY']
    ]
    day = pt.arange(1, len(data) + 1, dtype='float64')
    # For saved draws, broadcast each day across the parameter sets.
    if p['fol_0'].ndim == 1:
        day = day[:, None]
        tmin, tmax, radiation, co2, doy = [x[:, None] for x in (tmin, tmax, radiation, co2, doy)]
    onset = pulse(day, p['d_onset'], p['cr_onset'], pt.constant(1.001, dtype='float64'))
    fall = pulse(day, p['d_fall'], p['cr_fall'], 1 / p['c_lf'])
    rate = pt.exp(p['temperature_exponent'] * (tmin + tmax) / 2)
    cold = cold_limit(tmin, p['shutdown'], p['full'])

    initial = pt.stack([p[name + '_0'] for name in pool_names])
    constants = [p[key] for key in [
        'lma', 'ceff', 'f_auto', 'frac_fol', 'frac_lab', 'frac_roo',
        'theta_roo', 'theta_woo', 'theta_lit', 'theta_som', 'theta_min'
    ]]
    pools, lai, gpp, ra, rh, nee, fol_in, fol_out = pytensor.scan(
        fn=dalec_step,
        sequences=[tmin, tmax, radiation, co2, doy, onset, fall, rate, cold],
        outputs_info=[initial] + [None] * 7,
        non_sequences=constants, strict=True, return_updates=False
    )
    result = {'pools': pools, 'LAI': lai, 'GPP': gpp, 'Ra': ra, 'Rh': rh, 'NEE': nee}
    if foliage_flows:
        result.update(fol_in=fol_in, fol_out=fol_out)
    return result
