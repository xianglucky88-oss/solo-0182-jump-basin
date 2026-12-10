"""Forward and reverse uniformization with sufficient statistics for each short window."""
from math import fsum
from .kernel import multiply


def _reverse(values, kernel):
    return tuple(fsum(weight * values[j] for j, weight in row) for row in kernel.rows)


def action(values, kernel, series, *, backward=False):
    if series is None:
        return tuple(values)
    advance = _reverse if backward else multiply
    result = [0.0] * len(values)
    for k, weight in enumerate(series.weights):
        if k:
            values = advance(values, kernel)
        for i, value in enumerate(values):
            result[i] += weight * value
    return tuple(result)


def window_statistics(left, right, generator, kernel, series, width):
    """Return unnormalized dwell times and physical jump counts.

    The insertion integral uses w[k] * width / (k + 1) for each split
    of k virtual steps around the inserted state or edge.
    """
    if series is None:
        return tuple(a * b * width for a, b in zip(left, right)), (0.0,) * len(generator.transitions)
    coefficients = tuple(w * width / (k + 1) for k, w in enumerate(series.weights))
    reverse = [None] * len(coefficients)
    reverse[-1] = tuple(coefficients[-1] * b for b in right)
    # A counted jump is itself one of the retained virtual steps.
    edge_reverse = [None] * len(coefficients)
    edge_reverse[-1] = (0.0,) * len(right)
    for k in range(len(coefficients) - 2, -1, -1):
        carried = _reverse(reverse[k + 1], kernel)
        reverse[k] = tuple(coefficients[k] * b + c for b, c in zip(right, carried))
        edge_carried = _reverse(edge_reverse[k + 1], kernel)
        edge_reverse[k] = tuple(coefficients[k] * b + c for b, c in zip(right, edge_carried))
    dwell = [0.0] * len(left)
    jumps = [0.0] * len(generator.transitions)
    edges = tuple((generator.lookup[edge.source], generator.lookup[edge.target], edge.value)
                  for edge in generator.transitions)
    for k, message in enumerate(reverse):
        if k:
            left = multiply(left, kernel)
        for i, (a, b) in enumerate(zip(left, message)):
            dwell[i] += a * b
        for edge, (i, j, rate) in enumerate(edges):
            jumps[edge] += left[i] * edge_reverse[k][j] * rate
    return tuple(dwell), tuple(jumps)
