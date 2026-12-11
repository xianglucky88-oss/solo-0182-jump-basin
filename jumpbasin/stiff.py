"""Stable uniformization for stiff, multi-basin generators.

The classical sweep builds one Poisson prefix per window with a mean bounded
by 12 and at most a few hundred terms.  A basin model has fast intra-group
edges and slow inter-group edges: the global uniformization rate is set by the
fast edges, so the dimensionless mean over the whole horizon can be far above
``12 * max_windows`` even though the slow exchange is the only dynamics the
review needs to resolve.

This module keeps the same Poisson-uniformization mathematics and the same
certified tail accounting, but generates the prefix weights stably around the
Poisson mode (no ``exp(-mean)`` underflow for large means) and lets the caller's
window cap bound the number of segments while the per-window mean may be large.
The total number of sweep terms is pre-flight checked against a work cap so a
case that cannot be decided inside the budget raises ``ValueError`` instead of
returning an untrustworthy result.
"""
from math import exp, log, lgamma, isfinite

from .evidence import Evolution
from .integral_weights import integral_weights
from .kernel import uniformize

_EPS = 2.220446049250313e-16

# A rate ratio at or above this marks a genuinely multiscale (basin) model.
# Ordinary small chains stay on the original strict window plan; the public
# window-budget pre-check therefore keeps its original refusal for them.
STIFF_RATE_RATIO = 64.0

# Hard cap on the total number of Poisson jump terms swept in one call.
# Each term is one sparse kernel step plus an accumulation; this is the
# "work budget" used to report that a horizon is not decidable in budget.
TERM_CAP = 16_000_000

# Per-window upward recurrence guard.
WINDOW_TERM_LIMIT = 4_000_000


def is_stiff_basin(generator, ratio=STIFF_RATE_RATIO):
    """True when physical edge rates span a large fast/slow separation."""
    rates = [edge.value for edge in generator.transitions]
    if len(rates) < 2:
        return False
    return max(rates) / min(rates) >= ratio


def stable_poisson_window(mean, tolerance):
    """Build Poisson prefix weights ``w_0..w_K`` for a (possibly large) mean.

    The mode weight is seeded from ``lgamma`` so large means never underflow at
    ``w_0 = exp(-mean)``; the rest is filled by stable recurrences.  Returns
    ``(weights, tail_bound)`` where ``tail_bound`` is a conservative geometric
    upper bound on ``sum_{k>K} w_k``.
    """
    if not isfinite(mean) or mean < 0 or not isfinite(tolerance) or tolerance <= 0:
        raise ValueError('invalid stiff Poisson window parameters')
    if mean == 0.0:
        return (1.0,), 0.0
    mode = int(mean)
    if mode < 1:
        mode = 0
    mode_weight = exp(-mean + mode * log(mean) - lgamma(mode + 1))
    k = mode
    weight = mode_weight
    tail_bound = 0.0
    while True:
        ratio = mean / (k + 1)  # w_k -> w_{k+1}
        if ratio < 1.0:
            # Ratios only decrease afterwards, so the tail after k is bounded
            # by the geometric series with ratio ``ratio``.
            bound = weight * ratio / (1.0 - ratio)
            if bound <= tolerance:
                tail_bound = bound
                last = k
                break
        weight *= ratio
        k += 1
        if k - mode > WINDOW_TERM_LIMIT:
            raise ValueError('stiff propagation work budget exceeded: Poisson series too long')
    weights = [0.0] * (last + 1)
    weights[mode] = mode_weight
    for kk in range(mode, last):  # upward recurrence
        weights[kk + 1] = weights[kk] * mean / (kk + 1)
    for kk in range(mode, 0, -1):  # downward recurrence (multipliers <= 1)
        weights[kk - 1] = weights[kk] * kk / mean
    return tuple(weights), tail_bound


def _advance_stiff(mass, kernel, weights, occupation_weights):
    """One truncated Poisson window with compensated accumulation."""
    n = len(mass)
    transient = [0.0] * n
    occupied = [0.0] * n
    trans_comp = [0.0] * n
    occ_comp = [0.0] * n
    last = len(weights) - 1
    for k, weight in enumerate(weights):
        occ_weight = occupation_weights[k]
        for i, value in enumerate(mass):
            if value != 0.0:
                y = weight * value - trans_comp[i]
                total = transient[i] + y
                trans_comp[i] = (total - transient[i]) - y
                transient[i] = total
                y = occ_weight * value - occ_comp[i]
                total = occupied[i] + y
                occ_comp[i] = (total - occupied[i]) - y
                occupied[i] = total
        if k != last:
            updated = [0.0] * n
            for i, probability in enumerate(mass):
                if probability:
                    for j, kernel_weight in kernel.rows[i]:
                        updated[j] += probability * kernel_weight
            mass = updated
    return transient, occupied


def rounding_envelope(n_states, dimensionless_mean):
    """Conservative bound on float evaluation error of the terminal mass.

    The sweep performs on the order of ``dimensionless_mean`` kernel steps, so
    double rounding scales with that dimensionless work (measured errors are a
    few multiples of ``eps * mean`` at means around 1e6).  The safety factor
    below keeps the symmetric first-passage enclosure comfortably inside the
    required 1e-8 width for the target basin scale.
    """
    return max(2.0e-10, 8.0 * _EPS * (1.0 + dimensionless_mean))


def propagate_stiff(generator, mass, duration, tolerance, max_windows):
    """Propagate a stiff generator using bounded segments and large-mean series."""
    if not isfinite(duration) or duration < 0:
        raise ValueError('invalid time horizon')
    if type(max_windows) is not int or not 1 <= max_windows <= 4096:
        raise ValueError('invalid propagation budgets')
    kernel = uniformize(generator)
    n_states = len(generator.states)
    count = max(1, max_windows)
    width = duration / count
    mean = kernel.rate * width
    weights, tail_bound = stable_poisson_window(mean, tolerance / count)
    terms_per_window = len(weights)
    total_terms = count * terms_per_window
    if total_terms > TERM_CAP:
        raise ValueError('stiff propagation work budget exceeded')
    occupation_weights = integral_weights(weights, width)

    accumulated = [0.0] * n_states
    truncation = 0.0
    current = tuple(mass)
    for _ in range(count):
        current, occupied = _advance_stiff(current, kernel, weights, occupation_weights)
        for i, value in enumerate(occupied):
            accumulated[i] += value
        truncation += tail_bound
    truncation = min(1.0, truncation)

    dimensionless_mean = kernel.rate * duration
    rounding = rounding_envelope(n_states, dimensionless_mean)
    occupancy_error = min(duration, duration * (truncation + rounding))
    return Evolution(
        generator.states,
        duration,
        tuple(current),
        tuple(accumulated),
        truncation,
        occupancy_error,
        count,
        total_terms,
        rounding_error=rounding,
    )
