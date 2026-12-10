"""Density of observed exact jumps with right-censored final holding time."""
from math import fsum, inf, log
from .exposure import path_statistics

def path_likelihood(generator, path):
    exposure, counts = path_statistics(path)
    if any(s not in generator.lookup for s in exposure):
        raise ValueError('unknown path state')
    edge_rates = {(e.source, e.target): e.value for e in generator.transitions}
    if any(edge not in edge_rates for edge in counts):
        return -inf
    return fsum(count * log(edge_rates[edge]) for edge, count in counts.items()) - fsum(
        duration * generator.exits[generator.lookup[s]] for s, duration in exposure.items())
