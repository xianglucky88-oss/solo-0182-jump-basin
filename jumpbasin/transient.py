"""Finite-horizon transient and occupation with explicit truncation budgets."""
from math import isfinite
from .advance import advance
from .distribution import distribution
from .evidence import Evolution
from .kernel import uniformize
from .poisson import window
from .segments import subdivision
from .stiff import is_stiff_basin, propagate_stiff

def evolve(generator, initial, duration, tolerance=1e-10, max_windows=1024):
    return propagate(generator, distribution(generator, initial), duration, tolerance, max_windows)

def propagate(generator, mass, duration, tolerance, max_windows):
    if not isfinite(tolerance) or not 1e-14 <= tolerance < 1 or type(max_windows) is not int or not 1 <= max_windows <= 4096:
        raise ValueError('invalid propagation budgets')
    kernel = uniformize(generator)
    try:
        count, width = subdivision(kernel.rate, duration, max_windows)
    except ValueError:
        # The strict plan keeps every Poisson window mean at or below 12.
        # Stiff basin models (fast intra-group jumps, rare inter-group
        # exchange) cannot fit that plan inside the caller's window cap; route
        # them to the stable large-mean engine.  Ordinary single-scale models
        # keep the original pre-flight refusal (see the window-budget check).
        if is_stiff_basin(generator):
            return propagate_stiff(generator, mass, duration, tolerance, max_windows)
        raise
    if not kernel.rate or not duration:
        return Evolution(generator.states, duration, tuple(mass), tuple(p * duration for p in mass), 0, 0, 0, 0)
    if tolerance / count < 1e-15:
        raise ValueError('tolerance too small for the requested number of windows')
    series = window(kernel.rate * width, tolerance / count)
    accumulated = [0.0] * len(mass)
    error = occupation_error = 0.0
    for _ in range(count):
        mass, occupied = advance(mass, kernel, series, width)
        for i, value in enumerate(occupied):
            accumulated[i] += value
        occupation_error += width * (error + series.before_last)
        error += series.omitted
    return Evolution(generator.states, duration, tuple(mass), tuple(accumulated), min(1.0, error),
                     occupation_error, count, count * len(series.weights))
