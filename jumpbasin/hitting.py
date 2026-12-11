"""Treat first visits as target occupation of an absorbed chain."""
from dataclasses import dataclass
from math import fsum

from .absorb import absorb
from .distribution import distribution
from .itinerary import evolve_schedule
from .schedule import Phase, validate_schedule
from .stiff import propagate_stiff
from .support import reachable
from .transient import evolve

@dataclass(frozen=True, slots=True)
class FirstPassage:
    targets: tuple[tuple[str, float], ...]
    interval: tuple[float, float]
    restricted_mean: tuple[float, float]

def _passage_evolution(generator, initial, duration, options):
    """Propagate an absorbed chain, using the stiff engine if the strict
    window plan cannot fit the caller's budget (e.g. uniform-fast components
    left after target absorption)."""
    try:
        return evolve(generator, initial, duration, **options)
    except ValueError:
        tolerance = options.get('tolerance', 1e-10)
        max_windows = options.get('max_windows', 1024)
        return propagate_stiff(generator, distribution(generator, initial),
                                duration, tolerance, max_windows)

def summarize(chain_result, targets):
    targets = set(targets)
    values = tuple((s, p) for s, p in chain_result.probabilities().items() if s in targets)
    hit = fsum(p for _, p in values)
    dwell = fsum(t for s, t in chain_result.occupation().items() if s not in targets)
    rounding = getattr(chain_result, 'rounding_error', 0.0)
    if rounding > 0.0:
        # Stiff large-mean propagation: the series prefix is a lower estimate
        # and the carried rounding envelope is symmetric around it.  Combine
        # the rounding allowance below with the truncation bound above.
        lower = max(0.0, hit - rounding)
        upper = min(1.0, hit + chain_result.mass_error + rounding)
    else:
        lower = hit
        upper = min(1.0, hit + chain_result.mass_error)
    return FirstPassage(values, (lower, upper),
                        (dwell, min(chain_result.duration, dwell + chain_result.occupancy_error)))

def first_passage(generator, initial, targets, duration, **options):
    if isinstance(targets, str):
        targets = (targets,)
    targets = tuple(targets)
    # Structural unreachability is an exact zero first-passage probability;
    # report it as a closed (0, 0) interval so it is distinguishable from a
    # merely small/truncated hit and from a budget refusal.
    mass = distribution(generator, initial)
    origins = tuple(generator.states[i] for i, probability in enumerate(mass) if probability > 0.0)
    if not (reachable(generator, origins) & set(targets)):
        chain_result = _passage_evolution(absorb(generator, targets), initial, duration, options)
        dwell = fsum(t for s, t in chain_result.occupation().items() if s not in targets)
        return FirstPassage(tuple((target, 0.0) for target in targets), (0.0, 0.0),
                            (dwell, min(duration, dwell + chain_result.occupancy_error)))
    return summarize(_passage_evolution(absorb(generator, targets), initial, duration, options), targets)

def scheduled_passage(phases, initial, targets, **options):
    targets = tuple(targets)
    phases = tuple(Phase(p.duration, absorb(p.generator, targets)) for p in validate_schedule(phases))
    return summarize(evolve_schedule(phases, initial, **options).total, targets)
