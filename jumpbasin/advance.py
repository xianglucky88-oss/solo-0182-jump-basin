"""Propagate state and integrate occupation in the same jump-number sweep."""
from .integral_weights import integral_weights
from .kernel import multiply

def advance(mass, kernel, window, width):
    occupation_weights = integral_weights(window.weights, width)
    transient = [0.0] * len(mass)
    occupied = [0.0] * len(mass)
    last = len(window.weights) - 1
    for k, weight in enumerate(window.weights):
        for i, value in enumerate(mass):
            transient[i] += weight * value
            occupied[i] += occupation_weights[k] * value
        if k != last:
            mass = multiply(mass, kernel)
    return transient, occupied
