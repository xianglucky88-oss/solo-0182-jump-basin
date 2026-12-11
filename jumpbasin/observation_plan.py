"""Split each observation gap while bounding the work of the full path."""
from dataclasses import dataclass
from math import frexp, isfinite, ldexp
from .poisson import window
from .segments import subdivision


class WorkExceeded(ValueError):
    """The observation plan needs more windows or terms than the budget allows."""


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
    exponent: int = 0


@dataclass(frozen=True, slots=True)
class ObservationPlan:
    windows: tuple[ObservationWindow, ...]
    terms: int
    omission: float
    sensor_exponent: int = 0


def _subdivide(rate, duration, budget):
    try:
        return subdivision(rate, duration, budget)
    except ValueError as error:
        if 'window budget' in str(error):
            raise WorkExceeded(str(error)) from None
        raise


def _scale(weights):
    """Rescale a sensor by a power of two, tracking the removed exponent.

    A binary exponent keeps the sensor's shape bit-for-bit unchanged while
    bringing its largest weight near one, so forward and backward messages stay
    in the representable range even when the evidence itself is subnormal.  The
    removed factor is folded back into the log likelihood alone.
    """
    peak = max(weights)
    if not peak:
        return weights, 0
    exponent = -frexp(peak)[1]
    return tuple(ldexp(value, exponent) for value in weights), exponent


def make_plan(generator, kernel, path, limits, *, extended=False):
    segments = []
    previous = 0.0
    count = 0
    for index, snapshot in enumerate(path.snapshots):
        parts, width = _subdivide(kernel.rate, snapshot.time - previous, limits.windows - count)
        count += parts
        segments.append((parts, width, snapshot.weights(generator), index))
        previous = snapshot.time
    windows = []
    terms = 0
    omission = 0.0
    sensor_exponent = 0
    for parts, width, sensor, index in segments:
        mean = kernel.rate * width
        series = window(mean, limits.tolerance / count, extended=extended) if mean else None
        terms += parts * (len(series.weights) if series else 1)
        if terms > limits.terms:
            raise WorkExceeded('observation term budget exceeded')
        exponent = 0
        if sensor is not None and any(sensor):
            sensor, exponent = _scale(sensor)
        if series is not None:
            omission += parts * series.omitted
        sensor_exponent += exponent
        windows.extend(ObservationWindow(width, series, None, None) for _ in range(parts - 1))
        windows.append(ObservationWindow(width, series, sensor, index, exponent))
    # Each window mass is at most one, so the omitted tails contribute at most
    # their sum to the likelihood; restore the sensor scale removed above (the
    # sensors were multiplied by 2**exponent, so the original tail is smaller).
    omission = ldexp(omission, -sensor_exponent)
    return ObservationPlan(tuple(windows), terms, min(1.0, omission), sensor_exponent)
