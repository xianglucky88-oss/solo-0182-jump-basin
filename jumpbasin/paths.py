"""Sampled or externally reported paths with explicit right censoring."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Path:
    initial: str
    horizon: float
    events: tuple[tuple[float, str], ...]

    def __post_init__(self):
        events = tuple((t, s) for t, s in self.events)
        previous, state = 0.0, self.initial
        if not isfinite(self.horizon) or self.horizon < 0:
            raise ValueError('invalid path horizon')
        for time, target in events:
            if not previous < time < self.horizon or not target or state == target:
                raise ValueError('invalid physical path event')
            previous, state = time, target
        object.__setattr__(self, 'events', events)
