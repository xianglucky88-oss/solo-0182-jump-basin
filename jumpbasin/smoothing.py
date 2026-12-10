"""Infer hidden state probabilities, dwell times and physical jumps from snapshots."""
from dataclasses import dataclass
from math import exp, fsum, log, log1p
from .bridge_series import action, window_statistics
from .distribution import distribution
from .kernel import uniformize
from .observation_plan import Work, make_plan


class NoSnapshotSupport(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class SnapshotEvidence:
    states: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    log_likelihood: float
    absolute_likelihood_omission: float
    smoothed: tuple[tuple[float, ...], ...]
    dwell: tuple[tuple[float, ...], ...]
    jumps: tuple[tuple[float, ...], ...]
    windows: int
    terms: int

    @property
    def log_likelihood_upper(self):
        if not self.absolute_likelihood_omission:
            return self.log_likelihood
        high, low = sorted((self.log_likelihood, log(self.absolute_likelihood_omission)), reverse=True)
        return min(0.0, high + log1p(exp(low - high)))


def _weighted(left, right):
    return tuple(a * b for a, b in zip(left, right, strict=True))


def smooth_snapshots(generator, path, limits=Work()):
    kernel = uniformize(generator)
    plan = make_plan(generator, kernel, path, limits)
    forward = [distribution(generator, path.initial)]
    likelihood = []
    for window in plan.windows:
        predicted = action(forward[-1], kernel, window.series)
        observed = _weighted(predicted, window.sensor) if window.sensor is not None else predicted
        mass = fsum(observed)
        if not mass:
            raise NoSnapshotSupport('no representable probability for the observed prefix')
        likelihood.append(log(mass))
        forward.append(tuple(value / mass for value in observed))

    n, m = len(generator.states), len(generator.transitions)
    smoothed = [None] * len(path.snapshots)
    dwell = [[0.0] * n for _ in smoothed]
    jumps = [[0.0] * m for _ in smoothed]
    backward = (1.0,) * n
    interval = len(smoothed) - 1
    for position in reversed(range(len(plan.windows))):
        window = plan.windows[position]
        if window.sensor is not None:
            interval = window.snapshot
            state_mass = _weighted(forward[position + 1], backward)
            normalization = fsum(state_mass)
            if not normalization:
                raise NoSnapshotSupport('smoothed state mass underflowed')
            smoothed[interval] = tuple(value / normalization for value in state_mass)
            backward = _weighted(backward, window.sensor)
        left = forward[position]
        start_message = action(backward, kernel, window.series, backward=True)
        normalizer = fsum(_weighted(left, start_message))
        if not normalizer:
            raise NoSnapshotSupport('bridge normalization underflowed')
        exposed, counted = window_statistics(left, backward, generator, kernel, window.series, window.width)
        for i, value in enumerate(exposed):
            dwell[interval][i] += value / normalizer
        for i, value in enumerate(counted):
            jumps[interval][i] += value / normalizer
        scale = max(start_message)
        backward = tuple(value / scale for value in start_message)
    return SnapshotEvidence(generator.states, tuple((edge.source, edge.target) for edge in generator.transitions),
                            fsum(likelihood), plan.omission, tuple(smoothed), tuple(map(tuple, dwell)),
                            tuple(map(tuple, jumps)), len(plan.windows), plan.terms)
