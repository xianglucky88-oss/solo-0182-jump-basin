"""Integrated Poisson coefficients from positive, time-scaled reverse sums."""


def integral_weights(weights, duration):
    result = [0.0] * len(weights)
    tail = 0.0
    for k in range(len(weights) - 2, -1, -1):
        tail += weights[k] / (k + 1)
        result[k] = tail * duration
    return tuple(result)
