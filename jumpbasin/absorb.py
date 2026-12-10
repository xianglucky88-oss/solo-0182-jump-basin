"""Install absorbing goals without renumbering the original states."""
from .generators import Generator

def absorb(generator, targets):
    targets = frozenset(targets)
    if not targets or not targets <= generator.lookup.keys():
        raise ValueError('invalid absorption targets')
    return Generator(generator.states, tuple(e for e in generator.transitions if e.source not in targets))
