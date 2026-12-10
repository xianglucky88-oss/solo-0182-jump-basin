"""Compute observed holding time and physical transition counts."""
from collections import Counter, defaultdict
from math import fsum

def path_statistics(path):
    counts = Counter()
    durations = defaultdict(list)
    time, state = 0.0, path.initial
    for end, target in path.events:
        durations[state].append(end - time)
        counts[state, target] += 1
        time, state = end, target
    durations[state].append(path.horizon - time)
    return {s: fsum(values) for s, values in durations.items()}, dict(counts)
