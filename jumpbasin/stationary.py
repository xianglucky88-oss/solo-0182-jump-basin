"""Return stationary mass with a physically meaningful balance residual.

For stiff basin models the raw rate balance matrix spans many orders of
magnitude (fast intra-group rates versus rare inter-group rates), so a direct
float Gaussian solve can lose the weak exchange coupling or trip the pivot
guard.  The stationary distribution is therefore solved on the embedded
physical jump chain (entries are rate ratios in ``[0, 1]``) and converted with
the holding times ``pi_i ~ nu_i / exit_i``.  Small systems use a 60-digit
Decimal solve so extreme rate ratios still meet the 1e-8 reading contract; larger
systems use scaled partial pivoting with ``fsum`` refinement.
"""
from math import fsum

from decimal import Decimal, getcontext

from .classes import classes

_DECIMAL_LIMIT = 48
_DECIMAL_PRECISION = 60


def _gauss_solve(matrix, rhs, refinements=3):
    """Solve ``matrix x = rhs`` with scaled partial pivoting and refinement."""
    n = len(matrix)

    def eliminate(augmented):
        scales = [max(abs(value) for value in row[:-1]) for row in augmented]
        if not all(scales):
            raise ArithmeticError('singular balance system')
        for k in range(n):
            pivot_row = max(range(k, n), key=lambda i: abs(augmented[i][k]) / scales[i])
            augmented[k], augmented[pivot_row] = augmented[pivot_row], augmented[k]
            scales[k], scales[pivot_row] = scales[pivot_row], scales[k]
            pivot = augmented[k][k]
            if pivot == 0.0:
                raise ArithmeticError('singular balance system')
            for i in range(k + 1, n):
                factor = augmented[i][k] / pivot
                for j in range(k + 1, n + 1):
                    augmented[i][j] -= factor * augmented[k][j]
        answer = [0.0] * n
        for k in range(n - 1, -1, -1):
            answer[k] = ((augmented[k][-1]
                          - fsum(augmented[k][j] * answer[j] for j in range(k + 1, n)))
                         / augmented[k][k])
        return answer

    rows = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    answer = eliminate(rows)
    for _ in range(refinements):
        residual = [rhs[i] - fsum(matrix[i][j] * answer[j] for j in range(n)) for i in range(n)]
        if all(value == 0.0 for value in residual):
            break
        correction = eliminate([list(matrix[i]) + [residual[i]] for i in range(n)])
        answer = [answer[i] + correction[i] for i in range(n)]
    return answer


def _embedded_system(generator, states):
    """Build ``(P^T - I) nu = 0`` with the last row replaced by ``sum nu = 1``."""
    n = len(states)
    ordinal = {state: i for i, state in enumerate(states)}
    global_index = [generator.lookup[state] for state in states]
    exits = [generator.exits[i] for i in global_index]
    transition = [[0.0] * n for _ in range(n)]
    for local_source, source in enumerate(global_index):
        total = exits[local_source]
        for target_global, rate in generator.rows[source]:
            local_target = ordinal[generator.states[target_global]]
            transition[local_source][local_target] = rate / total
    matrix = [[0.0] * n for _ in range(n)]
    for equation_target in range(n):
        for source in range(n):
            matrix[equation_target][source] = (
                transition[source][equation_target]
                - (1.0 if source == equation_target else 0.0))
    matrix[-1] = [1.0] * n
    rhs = [0.0] * (n - 1) + [1.0]
    return matrix, rhs, exits


def _decimal_stationary(generator, states, exits):
    """High-precision embedded-chain solve; return local CTMC masses as floats."""
    getcontext().prec = _DECIMAL_PRECISION
    n = len(states)
    ordinal = {state: i for i, state in enumerate(states)}
    global_index = [generator.lookup[state] for state in states]
    rates = [[Decimal(str(rate)) for _, rate in generator.rows[source]]
             for source in global_index]
    targets = [[ordinal[generator.states[target]] for target, _ in generator.rows[source]]
               for source in global_index]
    exit_dec = [Decimal(str(exit_value)) for exit_value in exits]
    transition = [[Decimal(0)] * n for _ in range(n)]
    for i in range(n):
        for j, rate in zip(targets[i], rates[i], strict=True):
            transition[i][j] = rate / exit_dec[i]
    matrix = [[Decimal(0)] * n for _ in range(n)]
    for equation_target in range(n):
        for source in range(n):
            matrix[equation_target][source] = (
                transition[source][equation_target]
                - (Decimal(1) if source == equation_target else Decimal(0)))
    matrix[-1] = [Decimal(1)] * n
    rhs = [Decimal(0)] * (n - 1) + [Decimal(1)]
    augmented = [matrix[i][:] + [rhs[i]] for i in range(n)]
    for k in range(n):
        pivot_row = max(range(k, n), key=lambda i: abs(augmented[i][k]))
        augmented[k], augmented[pivot_row] = augmented[pivot_row], augmented[k]
        pivot = augmented[k][k]
        if pivot == 0:
            raise ArithmeticError('singular balance system')
        for i in range(k + 1, n):
            factor = augmented[i][k] / pivot
            for j in range(k + 1, n + 1):
                augmented[i][j] -= factor * augmented[k][j]
    nu = [Decimal(0)] * n
    for k in range(n - 1, -1, -1):
        nu[k] = ((augmented[k][-1]
                  - sum((augmented[k][j] * nu[j] for j in range(k + 1, n)), Decimal(0)))
                 / augmented[k][k])
    masses = [nu[i] / exit_dec[i] for i in range(n)]
    total = sum(masses, Decimal(0))
    return [float(value / total) for value in masses]


def stationary(generator):
    recurrent = [states for states, closed in classes(generator) if closed]
    if len(recurrent) != 1:
        raise ValueError('more than one stationary class')
    states = recurrent[0]
    n = len(states)
    matrix, rhs, exits = _embedded_system(generator, states)
    if n <= _DECIMAL_LIMIT:
        weights = _decimal_stationary(generator, states, exits)
    else:
        nu = _gauss_solve(matrix, rhs)
        if min(nu) < -1e-9:
            nu = _gauss_solve(matrix, rhs, refinements=8)
        if min(nu) < -1e-9:
            raise ArithmeticError('balance solve produced negative mass')
        nu = [max(0.0, value) for value in nu]
        nu_total = fsum(nu)
        nu = [value / nu_total for value in nu]
        weights = [nu[i] / exits[i] for i in range(n)]
        total = fsum(weights)
        weights = [value / total for value in weights]
    if min(weights) < -1e-10:
        raise ArithmeticError('balance solve produced negative mass')
    weights = [max(0.0, value) for value in weights]
    total = fsum(weights)
    weights = [value / total for value in weights]

    # Physically meaningful rate-form balance residual on the recurrent class.
    ordinal = {state: i for i, state in enumerate(states)}
    rate_matrix = [[0.0] * n for _ in range(n)]
    for i, state in enumerate(states):
        source = generator.lookup[state]
        rate_matrix[i][i] = -generator.exits[source]
        for target_global, rate in generator.rows[source]:
            rate_matrix[ordinal[generator.states[target_global]]][i] = rate
    residual = fsum(abs(fsum(row_value * mass_value for row_value, mass_value in zip(row, weights)))
                   for row in rate_matrix)
    selected = dict(zip(states, weights, strict=True))
    return {state: selected.get(state, 0.0) for state in generator.states}, residual
