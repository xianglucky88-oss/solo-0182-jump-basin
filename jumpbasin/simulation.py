"""Exact exponential holding, followed by a physical jump lottery."""
from math import inf, nextafter, isfinite
from random import Random
from .distribution import distribution
from .paths import Path

def simulate(generator, initial, horizon, seed, max_events=100_000):
    if not isfinite(horizon) or horizon < 0 or type(max_events) is not int or max_events < 0:
        raise ValueError('invalid path simulation limits')
    rng = Random(seed)
    i = rng.choices(range(len(generator.states)), weights=distribution(generator, initial), k=1)[0]
    origin, elapsed, events = i, 0.0, []
    while elapsed < horizon and generator.exits[i]:
        time = max(nextafter(elapsed, inf), elapsed + rng.expovariate(generator.exits[i]))
        if time >= horizon:
            break
        if len(events) == max_events:
            raise ValueError('simulation event budget exhausted')
        targets, weights = zip(*generator.rows[i])
        i = rng.choices(targets, weights, k=1)[0]
        events.append((time, generator.states[i]))
        elapsed = time
    return Path(generator.states[origin], horizon, tuple(events))
