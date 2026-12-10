"""Physical jumps carry a rate and a pair of distinct state identities."""
from dataclasses import dataclass
from math import isfinite

@dataclass(frozen=True, slots=True)
class Rate:
    source: str
    target: str
    value: float

    def __post_init__(self):
        if not self.source or not self.target or self.source == self.target or not isfinite(self.value) or self.value <= 0:
            raise ValueError('rate must be a finite positive physical jump')
