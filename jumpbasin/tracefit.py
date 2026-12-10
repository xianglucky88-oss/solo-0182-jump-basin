"""Estimate observed physical rates separately from unidentifiable states."""
from collections import Counter
from .exposure import path_statistics
from .generators import Generator
from .rates import Rate

def fit_observed(template, paths):
    seen, jumps, observed = Counter(), Counter(), False
    for path in paths:
        exposure, counts = path_statistics(path)
        if any(s not in template.lookup for s in exposure):
            raise ValueError('unknown observed state')
        seen.update(exposure)
        jumps.update(counts)
        observed = True
    if not observed:
        raise ValueError('at least one path required')
    permitted = {(e.source, e.target) for e in template.transitions}
    if not jumps.keys() <= permitted:
        raise ValueError('observed jump outside template topology')
    edges = []
    for edge in template.transitions:
        total = seen[edge.source]
        count = jumps[edge.source, edge.target]
        if total > 0 and count:
            edges.append(Rate(edge.source, edge.target, count / total))
        elif total == 0:
            edges.append(edge)
    return Generator(template.states, tuple(edges)), tuple(s for s in template.states if seen[s] == 0)
