"""Signed state rewards with a bound on absent occupancy contributions."""
from math import fsum, isfinite

def expected_reward(result, rates):
    if any(key not in result.states for key in rates) or any(not isfinite(x) for x in rates.values()):
        raise ValueError('invalid state rewards')
    vector = tuple(rates.get(s, 0.0) for s in result.states)
    estimate = fsum(w * t for w, t in zip(vector, result.occupied))
    return estimate, (estimate + min(0, *vector) * result.occupancy_error,
                      estimate + max(0, *vector) * result.occupancy_error)
