"""Read requested horizons in caller order using sequential evolution."""
from .itinerary import evolve_schedule
from .schedule import Phase

def landmarks(generator, initial, horizons, **controls):
    horizons = tuple(horizons)
    order = sorted(set(horizons))
    if not order or order[0] <= 0:
        raise ValueError('landmark times must be positive')
    widths = tuple(t - prior for prior, t in zip((0.0, *order), order))
    result = evolve_schedule(tuple(Phase(d, generator) for d in widths), initial, **controls)
    table, omitted = {}, 0.0
    for time, phase in zip(order, result.phases):
        omitted += phase.mass_error
        table[time] = phase.probabilities(), omitted
    return tuple(table[time] for time in horizons)
