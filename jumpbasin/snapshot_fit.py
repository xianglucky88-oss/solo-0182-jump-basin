"""EM for unobserved CTMC paths with shared and bounded physical rates."""
from dataclasses import dataclass
from math import fsum, inf, isfinite
from .generators import Generator
from .observation_plan import Work
from .rates import Rate
from .smoothing import smooth_snapshots


@dataclass(frozen=True, slots=True)
class RateGroup:
    edges: tuple[tuple[str, str], ...]
    lower: float = 1e-12
    upper: float = inf

    def __post_init__(self):
        edges = tuple(tuple(edge) for edge in self.edges)
        if not edges or len(edges) != len(set(edges)) or any(len(edge) != 2 for edge in edges):
            raise ValueError('group requires distinct physical edges')
        if not isfinite(self.lower) or self.lower <= 0 or not self.upper >= self.lower:
            raise ValueError('invalid shared rate bounds')
        object.__setattr__(self, 'edges', edges)


@dataclass(frozen=True, slots=True)
class SnapshotFitStep:
    log_likelihood: float
    log_likelihood_upper: float
    group_rates: tuple[float, ...]
    expected_jumps: tuple[float, ...]
    effective_exposure: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class SnapshotFit:
    generator: Generator
    steps: tuple[SnapshotFitStep, ...]
    stop: str


def _groups(generator, groups):
    edges = {(edge.source, edge.target): i for i, edge in enumerate(generator.transitions)}
    positions, used = [], set()
    for group in groups:
        if not set(group.edges) <= edges.keys() or used.intersection(group.edges):
            raise ValueError('groups must be disjoint subsets of the generator edges')
        used.update(group.edges)
        positions.append(tuple(edges[edge] for edge in group.edges))
    return tuple(positions)


def _expectation(generator, paths, positions, limits):
    likelihood, upper = [], []
    evidence_by_path = []
    for path in paths:
        evidence = smooth_snapshots(generator, path, limits)
        likelihood.append(evidence.log_likelihood * path.weight)
        upper.append(evidence.log_likelihood_upper * path.weight)
        evidence_by_path.append((path.weight, evidence))
    counts, exposures = [], []
    for group in positions:
        sources = tuple(generator.lookup[generator.transitions[i].source] for i in group)
        counts.append(fsum(weight * interval[i] for weight, evidence in evidence_by_path
                           for interval in evidence.jumps for i in group))
        exposures.append(fsum(weight * interval[i] for weight, evidence in evidence_by_path
                              for interval in evidence.dwell for i in sources))
    rates = tuple(generator.transitions[group[0]].value for group in positions)
    return SnapshotFitStep(fsum(likelihood), fsum(upper), rates, tuple(counts), tuple(exposures))


def fit_snapshots(generator, paths, groups=None, *, iterations=12, tolerance=1e-7, limits=Work()):
    paths = tuple(paths)
    groups = tuple(RateGroup(((edge.source, edge.target),)) for edge in generator.transitions) if groups is None else tuple(groups)
    if not paths or type(iterations) is not int or not 0 <= iterations <= 64 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid snapshot training inputs or stopping criterion')
    positions = _groups(generator, groups)
    for group, indices in zip(groups, positions):
        values = {generator.transitions[i].value for i in indices}
        if len(values) != 1 or not group.lower <= next(iter(values)) <= group.upper:
            raise ValueError('initial rates must already respect group equality and bounds')
    steps = [_expectation(generator, paths, positions, limits)]
    for _ in range(iterations):
        previous = steps[-1]
        proposed = tuple(min(group.upper, max(group.lower, count / exposure)) if exposure else current
                         for group, count, exposure, current in zip(groups, previous.expected_jumps,
                                                                    previous.effective_exposure, previous.group_rates))
        change = max((abs(a - b) / max(a, b) for a, b in zip(proposed, previous.group_rates)), default=0.0)
        if change <= tolerance:
            return SnapshotFit(generator, tuple(steps), 'converged')
        transitions = list(generator.transitions)
        for indices, value in zip(positions, proposed):
            for i in indices:
                edge = transitions[i]
                transitions[i] = Rate(edge.source, edge.target, value)
        candidate = Generator(generator.states, transitions)
        report = _expectation(candidate, paths, positions, limits)
        if report.log_likelihood < previous.log_likelihood:
            why = ('likelihood_decreased' if report.log_likelihood_upper < previous.log_likelihood - 1e-12
                   else 'truncation_limited')
            return SnapshotFit(generator, tuple(steps), why)
        generator = candidate
        steps.append(report)
    return SnapshotFit(generator, tuple(steps), 'iteration_limit')
