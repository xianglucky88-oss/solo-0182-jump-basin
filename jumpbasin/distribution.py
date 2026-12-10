"""Convert external probability labels into the canonical coordinates."""
from math import fsum, isclose, isfinite

def distribution(generator, weights):
    if isinstance(weights, str):
        weights = {weights: 1.0}
    if any(s not in generator.lookup for s in weights):
        raise ValueError('unknown initial state')
    mass = tuple(float(weights.get(s, 0)) for s in generator.states)
    if any(not isfinite(p) or p < 0 for p in mass):
        raise ValueError('invalid initial mass')
    total = fsum(mass)
    if not isclose(total, 1, rel_tol=1e-12):
        raise ValueError('initial mass must sum to one')
    return tuple(p / total for p in mass)

def labeled(states, values):
    return dict(zip(states, values, strict=True))
