"""Split each observation gap while bounding the work of the full path."""
from dataclasses import dataclass
from math import isfinite
from .poisson import window
from .segments import subdivision


@dataclass(frozen=True, slots=True)
class Work:
    windows: int = 2048
    terms: int = 150_000
    tolerance: float = 1e-10

    def __post_init__(self):
        if type(self.windows) is not int or not 1 <= self.windows <= 4096:
            raise ValueError('invalid observation window limit')
        if type(self.terms) is not int or not 1 <= self.terms <= 500_000:
            raise ValueError('invalid observation term limit')
        if not isfinite(self.tolerance) or not 1e-14 <= self.tolerance < 1:
            raise ValueError('invalid truncation tolerance')


@dataclass(frozen=True, slots=True)
class ObservationWindow:
    width: float
    series: object
    sensor: tuple | None
    snapshot: int | None


@dataclass(frozen=True, slots=True)
class ObservationPlan:
    windows: tuple[ObservationWindow, ...]
    terms: int
    omission: float


def make_plan(generator, kernel, path, limits):
    segments = []
    previous = 0.0
    count = 0
    for index, snapshot in enumerate(path.snapshots):
        parts, width = subdivision(kernel.rate, snapshot.time - previous, limits.windows - count)
        count += parts
        segments.append((parts, width, snapshot.weights(generator), index))
        previous = snapshot.time
    windows = []
    terms = 0
    omission = 0.0
    for parts, width, sensor, index in segments:
        mean = kernel.rate * width
        series = window(mean, limits.tolerance / count) if mean else None
        terms += parts * (len(series.weights) if series else 1)
        if terms > limits.terms:
            raise ValueError('observation term budget exceeded')
        if series is not None:
            omission += parts * series.omitted
        windows.extend(ObservationWindow(width, series, None, None) for _ in range(parts - 1))
        windows.append(ObservationWindow(width, series, sensor, index))
    return ObservationPlan(tuple(windows), terms, min(1.0, omission))
