"""Score exact paths against chronological changes in transition rates."""
from math import fsum, inf, isclose, log
from itertools import accumulate
from bisect import bisect_right
from .schedule import validate_schedule

def scheduled_likelihood(phases, path):
    phases = validate_schedule(phases)
    boundaries = tuple(accumulate(p.duration for p in phases))
    if not isclose(boundaries[-1], path.horizon, rel_tol=1e-12) or any(
            state not in phases[0].generator.lookup for state in (path.initial, *(s for _, s in path.events))):
        raise ValueError('path incompatible with the schedule')
    terms = []
    current, state = 0.0, path.initial
    for end, target in (*path.events, (path.horizon, None)):
        start = current
        for phase, boundary in zip(phases, boundaries):
            overlap = max(0, min(end, boundary) - max(start, boundary - phase.duration))
            terms.append(-overlap * phase.generator.exits[phase.generator.lookup[state]])
        if target is not None:
            idx = min(len(phases) - 1, bisect_right(boundaries, end))
            model = phases[idx].generator
            rate = dict(model.rows[model.lookup[state]]).get(model.lookup[target], 0)
            if not rate:
                return -inf
            terms.append(log(rate))
            current, state = end, target
    return fsum(terms)
