"""Compare normalized state-axis scenarios with signed probability changes."""
from .itinerary import evolve_schedule

def compare_schedules(early, late, initial, **options):
    baseline = evolve_schedule(early, initial, **options).total
    changed = evolve_schedule(late, initial, **options).total
    if baseline.states != changed.states or abs(baseline.duration - changed.duration) > 1e-12 * baseline.duration:
        raise ValueError('schedules must cover the same time and state axes')
    return {s: (q - p - baseline.mass_error, q - p + changed.mass_error)
            for s, p, q in zip(baseline.states, baseline.terminal, changed.terminal)}
