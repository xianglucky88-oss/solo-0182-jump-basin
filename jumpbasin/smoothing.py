"""Infer hidden state probabilities, dwell times and physical jumps from snapshots.

A successful call returns conditional state posteriors, per-interval dwell
times and physical jump counts that all agree with the same conditional set of
trajectories.  Three outcomes are kept distinct:

``SnapshotEvidence``
    credible conditional readout; its ``status`` is ``'supported'``.
``SnapshotWorkExceeded``
    the observations may be supported, but the public window or term budget
    cannot decide; the ``status`` is ``'snapshot_work_exceeded'``.
``NoSnapshotSupport``
    no conditional trajectory of the generator can produce the observations
    (or their mass is below the representable range); the ``status`` is
    ``'no_snapshot_support'``.
"""
from dataclasses import dataclass
from math import exp, fsum, log, log1p
from .bridge_series import (action, conditional_statistics, lse, log_action, log_series_reverse,
                            window_statistics)
from .distribution import distribution
from .kernel import uniformize
from .observation_plan import Work, WorkExceeded, make_plan

_LOG2 = log(2.0)


class NoSnapshotSupport(ValueError):
    """No conditional trajectory of the generator can produce the observations."""

    status = 'no_snapshot_support'

    def __init__(self, message):
        super().__init__(message)
        self.status = 'no_snapshot_support'


class SnapshotWorkExceeded(WorkExceeded):
    """The observations may be supported, but the current work budget cannot decide."""

    status = 'snapshot_work_exceeded'

    def __init__(self, message):
        super().__init__(message)
        self.status = 'snapshot_work_exceeded'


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
    def status(self):
        return 'supported'

    @property
    def log_likelihood_upper(self):
        if not self.absolute_likelihood_omission:
            return self.log_likelihood
        high, low = sorted((self.log_likelihood, log(self.absolute_likelihood_omission)), reverse=True)
        return min(0.0, high + log1p(exp(low - high)))


class _NeedMoreTerms(Exception):
    """The truncated series lost the observed mass or a bridge normalization."""


def _weighted(left, right):
    return tuple(a * b for a, b in zip(left, right, strict=True))


def _closure(generator):
    """States reachable through zero or more physical edges, per source state."""
    reach = []
    graph = tuple(tuple(j for j, _ in row) for row in generator.rows)
    for start in range(len(graph)):
        seen = {start}
        stack = [start]
        while stack:
            for j in graph[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        reach.append(frozenset(seen))
    return tuple(reach)


def _initial_support(generator, initial):
    if isinstance(initial, str):
        return frozenset((generator.lookup[initial],))
    return frozenset(generator.lookup[state] for state, mass in initial.items() if mass > 0)


def _feasible(generator, path):
    """Whether some conditional trajectory carries positive probability.

    This is a purely structural test on the physical support, so a rare but
    reachable observation is never mistaken for an impossible one.
    """
    reach = _closure(generator)
    support = _initial_support(generator, path.initial)
    previous = 0.0
    for snapshot in path.snapshots:
        if snapshot.time > previous:
            support = frozenset(j for i in support for j in reach[i])
        positive = frozenset(i for i, weight in enumerate(snapshot.weights(generator)) if weight > 0)
        support &= positive
        if not support:
            return False
        previous = snapshot.time
    return True


def _needs_log(series):
    """Whether the series weights have dropped out of the normal range.

    Subnormal or underflowed Poisson weights lose relative precision, so the
    bridge statistics are evaluated with log-sum-exp instead of separate
    divisions.  Ordinary windows keep the direct recurrence unchanged.
    """
    if series is None:
        return False
    return any(0.0 < weight < 1e-290 for weight in series.weights)


def _evaluate(generator, kernel, path, plan):
    n, m = len(generator.states), len(generator.transitions)
    forward = [distribution(generator, path.initial)]
    log_likelihood = 0.0
    smallest = float('inf')
    for window in plan.windows:
        predicted = log_action(forward[-1], kernel, window.series)
        if window.sensor is not None:
            predicted = tuple(value + log(weight) if weight > 0 else -float('inf')
                              for value, weight in zip(predicted, window.sensor))
        top = max(predicted)
        if top == -float('inf'):
            raise _NeedMoreTerms
        weights = [exp(value - top) for value in predicted]
        mass = fsum(weights)
        # The sensor was divided by a power of two to keep the messages
        # representable; its full evidence still counts toward the likelihood.
        log_likelihood += top + log(mass) - window.exponent * _LOG2
        smallest = min(smallest, top + log(mass))
        forward.append(tuple(value / mass for value in weights))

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
                raise _NeedMoreTerms
            smoothed[interval] = tuple(value / normalization for value in state_mass)
            backward = _weighted(backward, window.sensor)
        left = forward[position]
        if _needs_log(window.series):
            # The reverse message and its normalizer can both fall below the
            # normal range for a rare bridge; keep them in the log domain.
            log_back = tuple(log(value) if value > 0 else -float('inf') for value in backward)
            start_message = log_series_reverse(log_back, kernel, window.series)
            log_normalizer = lse([log(value) + message if value > 0 else -float('inf')
                                  for value, message in zip(left, start_message)])
            if log_normalizer == -float('inf'):
                raise _NeedMoreTerms
            exposed, counted = conditional_statistics(
                left, backward, generator, kernel, window.series, window.width)
            top = max(start_message)
            backward = tuple(exp(value - top) for value in start_message)
        else:
            start_message = action(backward, kernel, window.series, backward=True)
            normalizer = fsum(_weighted(left, start_message))
            if not normalizer:
                raise _NeedMoreTerms
            raw_dwell, raw_jumps = window_statistics(
                left, backward, generator, kernel, window.series, window.width)
            exposed = tuple(value / normalizer for value in raw_dwell)
            counted = tuple(value / normalizer for value in raw_jumps)
            scale = max(start_message)
            backward = tuple(value / scale for value in start_message)
        for i, value in enumerate(exposed):
            dwell[interval][i] += value
        for i, value in enumerate(counted):
            jumps[interval][i] += value
    return SnapshotEvidence(generator.states, tuple((edge.source, edge.target) for edge in generator.transitions),
                            log_likelihood, plan.omission, tuple(smoothed), tuple(map(tuple, dwell)),
                            tuple(map(tuple, jumps)), len(plan.windows), plan.terms), smallest


def _attempt(generator, kernel, path, limits, *, tolerance=None, extended=False):
    if tolerance is None:
        plan = make_plan(generator, kernel, path, limits, extended=extended)
    else:
        scaled = Work(windows=limits.windows, terms=limits.terms, tolerance=tolerance)
        plan = make_plan(generator, kernel, path, scaled, extended=extended)
    return _evaluate(generator, kernel, path, plan)


def smooth_snapshots(generator, path, limits=Work()):
    if not _feasible(generator, path):
        raise NoSnapshotSupport('no conditional trajectory reaches the observations')
    kernel = uniformize(generator)
    floor = 1e-14
    try:
        evidence, smallest = _attempt(generator, kernel, path, limits)
    except WorkExceeded as error:
        raise SnapshotWorkExceeded(str(error)) from None
    except _NeedMoreTerms:
        return _complete(generator, kernel, path, limits)
    # A tiny observed mass can be comparable to the omitted Poisson tail.
    # Tighten the truncation before giving up on accuracy, and keep every term
    # only when even the smallest permitted tolerance is not enough.
    target = exp(smallest) * 1e-9
    if evidence.absolute_likelihood_omission and evidence.absolute_likelihood_omission > target:
        tightened = min(limits.tolerance, max(floor, target))
        if tightened < limits.tolerance:
            try:
                candidate, candidate_smallest = _attempt(generator, kernel, path, limits, tolerance=tightened)
            except WorkExceeded as error:
                raise SnapshotWorkExceeded(str(error)) from None
            except _NeedMoreTerms:
                return _complete(generator, kernel, path, limits)
            if not candidate.absolute_likelihood_omission or candidate.absolute_likelihood_omission <= exp(candidate_smallest) * 1e-9:
                return candidate
        return _complete(generator, kernel, path, limits)
    return evidence


def _complete(generator, kernel, path, limits):
    """Retry with the full representable Poisson series, or report the budget."""
    try:
        evidence, _ = _attempt(generator, kernel, path, limits, extended=True)
    except WorkExceeded as error:
        raise SnapshotWorkExceeded(str(error)) from None
    except _NeedMoreTerms:
        raise NoSnapshotSupport('the observations need mass below the representable range') from None
    return evidence
