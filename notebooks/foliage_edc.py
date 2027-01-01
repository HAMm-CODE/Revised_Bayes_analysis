"""Foliage-only steady-state constraint from thesis decision D44."""
import math
import pytensor.tensor as pt
from dalec import forward


def foliage_constraint(graph, start):
    # Include the starting stock. D44 used 365-day intervals, even in leap years.
    foliage = graph['pools'][:, 1]
    snapshots = pt.concatenate([pt.as_tensor_variable(start)[None], foliage[364::365]])
    inputs = graph['fol_in'].sum(axis=0)
    losses = graph['fol_out'].sum(axis=0)
    ratio = (inputs / losses) * snapshots.mean(axis=0) / start
    log_weight = -0.5 * (pt.log(ratio) / math.log(2.0)) ** 2
    return ratio, log_weight


def constrained_forward(data, parameters):
    """Call once inside pm.Model() with calibration drivers only."""
    import pymc as pm

    graph = forward(data, parameters, foliage_flows=True)
    ratio, log_weight = foliage_constraint(graph, parameters['fol_0'])
    pm.Deterministic('foliage_rs', ratio)
    pm.Potential('foliage_steady_state', log_weight)
    return graph
