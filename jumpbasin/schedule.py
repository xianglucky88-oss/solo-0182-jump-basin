"""A schedule has strictly positive durations and one shared state axis."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Phase:
    duration: float
    generator: object

    def __post_init__(self):
        if not isfinite(self.duration) or self.duration <= 0:
            raise ValueError('invalid phase duration')

def validate_schedule(phases):
    phases = tuple(phases)
    if not 1 <= len(phases) <= 64 or any(p.generator.states != phases[0].generator.states for p in phases):
        raise ValueError('incompatible phase state axes or schedule length')
    return phases
