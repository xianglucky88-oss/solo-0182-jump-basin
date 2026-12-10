"""Build full prefix weights with a geometric upper bound on the tail."""
from dataclasses import dataclass
from math import exp

@dataclass(frozen=True, slots=True)
class Window:
    weights: tuple[float, ...]
    omitted: float
    before_last: float

def window(mean, tolerance):
    if not 0 <= mean <= 12 or not 1e-15 <= tolerance < 1:
        raise ValueError('unsupported Poisson window')
    weights = [exp(-mean)]
    for k in range(1, 256):
        weight = weights[-1] * mean / k
        weights.append(weight)
        ratio = mean / (k + 1)
        if ratio < 1:
            bound = weight / (1 - ratio)
            if bound <= tolerance:
                return Window(tuple(weights), ratio * bound, bound)
    raise ArithmeticError('Poisson series did not meet tolerance')
