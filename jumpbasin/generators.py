"""Canonical rate rows; holding rate is the sum of outward edges."""
from dataclasses import dataclass, field
from math import fsum
from .labels import index_states

@dataclass(frozen=True, slots=True)
class Generator:
    states: tuple[str, ...]
    transitions: tuple
    lookup: object = field(init=False, repr=False, compare=False)
    rows: tuple = field(init=False, repr=False)
    exits: tuple = field(init=False)

    def __post_init__(self):
        states, ids = index_states(self.states)
        rows = [{} for _ in states]
        edges = tuple(self.transitions)
        for edge in edges:
            if edge.source not in ids or edge.target not in ids:
                raise ValueError('unknown edge endpoint')
            i, j = ids[edge.source], ids[edge.target]
            if j in rows[i]:
                raise ValueError('duplicate physical edge')
            rows[i][j] = edge.value
        frozen = tuple(tuple(sorted(r.items())) for r in rows)
        object.__setattr__(self, 'states', states)
        object.__setattr__(self, 'lookup', ids)
        object.__setattr__(self, 'transitions', edges)
        object.__setattr__(self, 'rows', frozen)
        object.__setattr__(self, 'exits', tuple(fsum(v for _, v in row) for row in frozen))
