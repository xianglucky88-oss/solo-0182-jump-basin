"""Expose conditional mean occupation fractions and the lost time budget."""
def occupation_fraction(result):
    if result.duration <= 0:
        raise ValueError('fractions require positive elapsed time')
    return {s: (t / result.duration, min(1.0, (t + result.occupancy_error) / result.duration))
            for s, t in result.occupation().items()}
