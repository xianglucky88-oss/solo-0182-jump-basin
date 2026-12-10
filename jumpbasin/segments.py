"""Keep local Poisson means in a stable forward-recurrence range."""
from math import ceil, isfinite

def subdivision(rate, duration, max_windows):
    if not isfinite(duration) or duration < 0:
        raise ValueError('invalid time horizon')
    mean = rate * duration
    if not isfinite(mean) or mean > 12 * max_windows:
        raise ValueError('time horizon exceeds the window budget')
    count = max(1, ceil(mean / 12))
    width = duration / count
    if rate * width > 12:
        count += 1
        width = duration / count
    if count > max_windows:
        raise ValueError('time horizon exceeds the window budget')
    return count, width
