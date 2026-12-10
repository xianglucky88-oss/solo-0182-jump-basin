"""Stable state coordinates independent of edge insertion order."""
from types import MappingProxyType

def index_states(states):
    states = tuple(states)
    if not 1 <= len(states) <= 256 or any(not isinstance(x, str) or not x for x in states):
        raise ValueError('expected 1 to 256 named states')
    index = {state: i for i, state in enumerate(states)}
    if len(index) != len(states):
        raise ValueError('duplicate state')
    return states, MappingProxyType(index)
