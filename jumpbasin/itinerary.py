"""Carry unnormalized lower mass across generator changes."""
from dataclasses import dataclass
from .distribution import distribution
from .evidence import Evolution
from .schedule import validate_schedule
from .transient import propagate

@dataclass(frozen=True, slots=True)
class Itinerary:
    phases: tuple[Evolution, ...]
    total: Evolution

def evolve_schedule(phases, initial, tolerance=1e-9, max_windows=1024):
    phases = validate_schedule(phases)
    if type(max_windows) is not int or max_windows < 1:
        raise ValueError('invalid schedule window budget')
    states = phases[0].generator.states
    mass = distribution(phases[0].generator, initial)
    cumulative = [0.0] * len(states)
    error = occupied_error = elapsed = 0.0
    used_windows = used_terms = 0
    records = []
    for phase in phases:
        remaining = max_windows - used_windows
        if remaining == 0 and max(phase.generator.exits):
            raise ValueError('schedule window budget exhausted')
        result = propagate(phase.generator, mass, phase.duration, tolerance / len(phases), max(1, remaining))
        mass = result.terminal
        elapsed += phase.duration
        for i, value in enumerate(result.occupied):
            cumulative[i] += value
        occupied_error += error * phase.duration + result.occupancy_error
        error += result.mass_error
        used_windows += result.windows
        used_terms += result.series_terms
        records.append(result)
    return Itinerary(tuple(records), Evolution(states, elapsed, mass, tuple(cumulative), min(error, 1.0),
                                              occupied_error, used_windows, used_terms))
