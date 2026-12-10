"""Return stationary mass with a physically meaningful balance residual."""
from math import fsum
from .balance_solve import solve
from .classes import classes
from .distribution import labeled

def stationary(generator):
    recurrent = [states for states, closed in classes(generator) if closed]
    if len(recurrent) != 1:
        raise ValueError('more than one stationary class')
    states = recurrent[0]
    n = len(states)
    ordinal = {s: i for i, s in enumerate(states)}
    matrix = [[0.0] * n for _ in range(n)]
    for i, s in enumerate(states):
        source = generator.lookup[s]
        matrix[i][i] = -generator.exits[source]
        for j, rate in generator.rows[source]:
            matrix[ordinal[generator.states[j]]][i] = rate
    weights = solve([*matrix[:-1], [1.0] * n], [0.0] * (n - 1) + [1.0])
    if min(weights) < -1e-10:
        raise ArithmeticError('balance solve produced negative mass')
    total = fsum(max(0.0, x) for x in weights)
    weights = [max(0.0, x) / total for x in weights]
    residual = fsum(abs(fsum(a * b for a, b in zip(row, weights))) for row in matrix)
    selected = labeled(states, weights)
    return {s: selected.get(s, 0.0) for s in generator.states}, residual
