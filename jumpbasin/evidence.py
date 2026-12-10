"""Numerical truncation evidence belongs to the specific propagated mass."""
from dataclasses import dataclass
from math import fsum
from .distribution import labeled

@dataclass(frozen=True, slots=True)
class Evolution:
    states: tuple[str, ...]
    duration: float
    terminal: tuple[float, ...]
    occupied: tuple[float, ...]
    mass_error: float
    occupancy_error: float
    windows: int
    series_terms: int

    def probabilities(self):
        return labeled(self.states, self.terminal)

    def occupation(self):
        return labeled(self.states, self.occupied)

    @property
    def observed_mass(self):
        return fsum(self.terminal)
