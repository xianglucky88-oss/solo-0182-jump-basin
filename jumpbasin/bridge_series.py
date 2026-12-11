"""Forward and reverse uniformization with sufficient statistics for each short window."""
from math import exp, fsum, inf, log, log1p
from .kernel import multiply

_NEG = -inf


def _reverse(values, kernel):
    return tuple(fsum(weight * values[j] for j, weight in row) for row in kernel.rows)


def action(values, kernel, series, *, backward=False):
    if series is None:
        return tuple(values)
    advance = _reverse if backward else multiply
    result = [0.0] * len(values)
    for k, weight in enumerate(series.weights):
        if k:
            values = advance(values, kernel)
        for i, value in enumerate(values):
            result[i] += weight * value
    return tuple(result)


def log_action(values, kernel, series, *, backward=False):
    """Evaluate a Poisson-weighted sum in the log domain.

    When the observed mass is subnormal, the direct weights lose accuracy long
    before they vanish.  Each state's sum is factored by its own largest term
    so the rarest reachable observations keep full precision.
    """
    if series is None:
        return tuple(log(value) if value > 0 else _NEG for value in values)
    advance = _reverse if backward else multiply
    logs = series.log_weights
    forward = [values]
    for _ in range(len(logs) - 1):
        forward.append(advance(forward[-1], kernel))
    result = []
    for i in range(len(values)):
        top = _NEG
        for k in range(len(logs)):
            value = forward[k][i]
            if value > 0:
                top = max(top, logs[k] + log(value))
        if top == _NEG:
            result.append(_NEG)
            continue
        total = 0.0
        for k in range(len(logs)):
            value = forward[k][i]
            if value > 0:
                total += exp(logs[k] + log(value) - top)
        result.append(top + log(total))
    return tuple(result)


def window_statistics(left, right, generator, kernel, series, width):
    """Return unnormalized dwell times and physical jump counts.

    The insertion integral uses w[k] * width / (k + 1) for each split
    of k virtual steps around the inserted state or edge.
    """
    if series is None:
        return tuple(a * b * width for a, b in zip(left, right)), (0.0,) * len(generator.transitions)
    coefficients = tuple(w * width / (k + 1) for k, w in enumerate(series.weights))
    reverse = [None] * len(coefficients)
    reverse[-1] = tuple(coefficients[-1] * b for b in right)
    # A counted jump is itself one of the retained virtual steps.
    edge_reverse = [None] * len(coefficients)
    edge_reverse[-1] = (0.0,) * len(right)
    for k in range(len(coefficients) - 2, -1, -1):
        carried = _reverse(reverse[k + 1], kernel)
        reverse[k] = tuple(coefficients[k] * b + c for b, c in zip(right, carried))
        edge_carried = _reverse(edge_reverse[k + 1], kernel)
        edge_reverse[k] = tuple(coefficients[k] * b + c for b, c in zip(right, edge_carried))
    dwell = [0.0] * len(left)
    jumps = [0.0] * len(generator.transitions)
    edges = tuple((generator.lookup[edge.source], generator.lookup[edge.target], edge.value)
                  for edge in generator.transitions)
    for k, message in enumerate(reverse):
        if k:
            left = multiply(left, kernel)
        for i, (a, b) in enumerate(zip(left, message)):
            dwell[i] += a * b
        for edge, (i, j, rate) in enumerate(edges):
            jumps[edge] += left[i] * edge_reverse[k][j] * rate
    return tuple(dwell), tuple(jumps)


def conditional_statistics(left, right, generator, kernel, series, width):
    """Conditional dwell times and jump counts, evaluated in the log domain.

    ``left`` and ``right`` are normalized forward and backward messages.  The
    bridge normalizer and its sufficient statistics all carry a common factor
    of the Poisson weight that makes a rare path possible; when that factor is
    subnormal, dividing separately rounded floats loses most of its digits.
    Summing each state or edge as a log-sum-exp over jump numbers keeps the
    ratio accurate even far below the normal floating-point range.
    """
    edges = tuple((generator.lookup[edge.source], generator.lookup[edge.target], edge.value)
                  for edge in generator.transitions)
    logs = series.log_weights if series is not None else (0.0,)
    log_rows = _kernel_logs(kernel) if series is not None else ()
    ll = tuple(log(value) if value > 0 else _NEG for value in left)
    lr = tuple(log(value) if value > 0 else _NEG for value in right)
    terms = len(logs)
    forward = [ll]
    for _ in range(terms - 1):
        forward.append(_log_multiply(forward[-1], log_rows))
    backward = [lr]
    for _ in range(terms - 1):
        backward.append(_log_reverse(backward[-1], log_rows))
    # The start message is the series-weighted reverse message at the left edge.
    start = [_NEG] * len(left)
    for m in range(terms):
        for i, value in enumerate(backward[m]):
            if value != _NEG:
                start[i] = _lse2(start[i], value + logs[m])
    normalizer = _lse([a + b for a, b in zip(ll, start)])
    if normalizer == _NEG:
        return (0.0,) * len(left), (0.0,) * len(edges)
    log_width = log(width) if width > 0 else _NEG
    dwell = []
    for i in range(len(left)):
        pieces = []
        for m in range(terms):
            split = _lse([forward[k][i] + backward[m - k][i] for k in range(m + 1)])
            if split != _NEG:
                pieces.append(logs[m] + log_width - log(m + 1) + split)
        total = _lse(pieces)
        dwell.append(exp(total - normalizer) if total != _NEG else 0.0)
    jumps = []
    for i, j, rate in edges:
        pieces = []
        for m in range(terms - 1):
            split = _lse([forward[k][i] + backward[m - k][j] for k in range(m + 1)])
            if split != _NEG:
                pieces.append(logs[m] + log_width - log(m + 1) + split)
        total = _lse(pieces)
        # The physical rate belongs in the exponent: the unnormalized count is
        # far above the bridge mass before the rate cancels it.
        jumps.append(exp(total - normalizer + log(rate)) if total != _NEG else 0.0)
    return tuple(dwell), tuple(jumps)


def log_series_reverse(log_values, kernel, series):
    """Apply a Poisson series with the reverse kernel to log-domain values."""
    logs = series.log_weights if series is not None else (0.0,)
    log_rows = _kernel_logs(kernel)
    state = tuple(log_values)
    result = [_NEG] * len(log_values)
    for m in range(len(logs)):
        if m:
            state = _log_reverse(state, log_rows)
        for i, value in enumerate(state):
            if value != _NEG:
                result[i] = _lse2(result[i], value + logs[m])
    return tuple(result)


def lse(values):
    """Numerically stable log-sum-exp used by the smoothing layer."""
    return _lse(values)


def _kernel_logs(kernel):
    return tuple(tuple((j, log(weight)) for j, weight in row if weight > 0) for row in kernel.rows)


def _lse(values):
    top = _NEG
    for value in values:
        if value > top:
            top = value
    if top == _NEG:
        return _NEG
    return top + log(fsum(exp(value - top) for value in values if value != _NEG))


def _lse2(left, right):
    if left == _NEG:
        return right
    if right == _NEG:
        return left
    if left < right:
        left, right = right, left
    return left + log1p(exp(right - left))


def _log_multiply(values, log_rows):
    output = [_NEG] * len(values)
    for i, value in enumerate(values):
        if value == _NEG:
            continue
        for j, weight in log_rows[i]:
            output[j] = _lse2(output[j], value + weight)
    return output


def _log_reverse(values, log_rows):
    output = []
    for row in log_rows:
        total = _NEG
        for j, weight in row:
            if values[j] != _NEG:
                total = _lse2(total, values[j] + weight)
        output.append(total)
    return output
