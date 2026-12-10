"""Build the embedded discrete chain without inventing physical self-jumps."""
from dataclasses import dataclass
from math import fsum

@dataclass(frozen=True, slots=True)
class Kernel:
    rate: float
    rows: tuple

def uniformize(generator):
    rate = max(generator.exits)
    if rate == 0:
        return Kernel(0, ())
    rows = []
    for i, edges in enumerate(generator.rows):
        probabilities = tuple((j, value / rate) for j, value in edges)
        holding = max(0.0, 1 - fsum(p for _, p in probabilities))
        rows.append((*probabilities, (i, holding)))
    return Kernel(rate, tuple(rows))

def multiply(mass, kernel):
    output = [0.0] * len(mass)
    for p, row in zip(mass, kernel.rows, strict=True):
        if p:
            for j, weight in row:
                output[j] += p * weight
    return output
