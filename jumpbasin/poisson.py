"""Build full prefix weights with a geometric upper bound on the tail."""
from dataclasses import dataclass
from math import exp, log

@dataclass(frozen=True, slots=True)
class Window:
    weights: tuple[float, ...]
    omitted: float
    before_last: float
    log_weights: tuple[float, ...] = ()

def window(mean, tolerance, *, extended=False):
    if not 0 <= mean <= 12 or not 1e-15 <= tolerance < 1:
        raise ValueError('unsupported Poisson window')
    if extended:
        return _complete(mean)
    weights = [exp(-mean)]
    for k in range(1, 256):
        weight = weights[-1] * mean / k
        weights.append(weight)
        ratio = mean / (k + 1)
        if ratio < 1:
            bound = weight / (1 - ratio)
            if bound <= tolerance:
                return _wrap(weights, ratio * bound, bound, mean)
    raise ArithmeticError('Poisson series did not meet tolerance')

def _wrap(weights, omitted, before_last, mean):
    """Attach log weights that stay accurate when the value is subnormal."""
    log_weights = []
    current = 0.0
    log_mean = log(mean) if mean > 0 else None
    for k in range(len(weights)):
        if k:
            current += log_mean - log(k) if log_mean is not None else -float('inf')
        else:
            current = -mean
        log_weights.append(current)
    return Window(tuple(weights), omitted, before_last, tuple(log_weights))

def _complete(mean):
    """Keep every term whose logarithmic weight is still meaningful.

    Rare but genuinely reachable observations can need terms far beyond the
    absolute truncation tolerance, and a term's value can underflow to zero
    while its logarithm stays informative.  Those terms are kept here so
    support is decided by the process rather than by the size of the evidence.
    """
    weights = [exp(-mean)]
    log_weights = [-mean]
    log_mean = log(mean) if mean > 0 else None
    for k in range(1, 4096):
        weight = weights[-1] * mean / k
        current = log_mean - log(k)
        log_weights.append(log_weights[-1] + current if log_mean is not None else -float('inf'))
        weights.append(weight)
        if log_weights[-1] < -1.0e4:
            break
    return Window(tuple(weights), 0.0, 0.0, tuple(log_weights))
