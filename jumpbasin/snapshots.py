"""Discrete observations of a continuous path, with optional soft sensors."""
from dataclasses import dataclass
from math import isfinite
from types import MappingProxyType


@dataclass(frozen=True, slots=True)
class Snapshot:
    time: float
    evidence: object

    def __post_init__(self):
        if not isfinite(self.time) or self.time < 0:
            raise ValueError('snapshot time must be finite and nonnegative')
        evidence = {self.evidence: 1.0} if isinstance(self.evidence, str) else dict(self.evidence)
        if not evidence or not any(evidence.values()) or any(not isfinite(p) or not 0 <= p <= 1
                                                             for p in evidence.values()):
            raise ValueError('snapshot requires nonzero likelihood weights in [0, 1]')
        object.__setattr__(self, 'evidence', MappingProxyType(evidence))

    def weights(self, generator):
        if not self.evidence.keys() <= generator.lookup.keys():
            raise ValueError('snapshot refers to an unknown state')
        return tuple(self.evidence.get(state, 0.0) for state in generator.states)


@dataclass(frozen=True, slots=True)
class SnapshotPath:
    initial: object
    snapshots: tuple[Snapshot, ...]
    weight: float = 1.0

    def __post_init__(self):
        snapshots = tuple(self.snapshots)
        if not snapshots or any(a.time >= b.time for a, b in zip(snapshots, snapshots[1:])):
            raise ValueError('snapshot times must be strictly increasing')
        if not isfinite(self.weight) or self.weight <= 0:
            raise ValueError('path weight must be finite and positive')
        object.__setattr__(self, 'snapshots', snapshots)
        if not isinstance(self.initial, str):
            object.__setattr__(self, 'initial', MappingProxyType(dict(self.initial)))
