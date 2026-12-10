"""Treat first visits as target occupation of an absorbed chain."""
from dataclasses import dataclass
from math import fsum
from .absorb import absorb
from .itinerary import evolve_schedule
from .schedule import Phase, validate_schedule
from .transient import evolve

@dataclass(frozen=True, slots=True)
class FirstPassage:
    targets: tuple[tuple[str, float], ...]
    interval: tuple[float, float]
    restricted_mean: tuple[float, float]

def summarize(chain_result, targets):
    targets = set(targets)
    values = tuple((s, p) for s, p in chain_result.probabilities().items() if s in targets)
    hit = fsum(p for _, p in values)
    dwell = fsum(t for s, t in chain_result.occupation().items() if s not in targets)
    return FirstPassage(values, (hit, min(1.0, hit + chain_result.mass_error)),
                        (dwell, min(chain_result.duration, dwell + chain_result.occupancy_error)))

def first_passage(generator, initial, targets, duration, **options):
    targets = tuple(targets)
    return summarize(evolve(absorb(generator, targets), initial, duration, **options), targets)

def scheduled_passage(phases, initial, targets, **options):
    targets = tuple(targets)
    phases = tuple(Phase(p.duration, absorb(p.generator, targets)) for p in validate_schedule(phases))
    return summarize(evolve_schedule(phases, initial, **options).total, targets)
