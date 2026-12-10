"""Reachability of physical jumps, excluding virtual self-loops."""
def reachable(generator, origins):
    origins = tuple(origins)
    if any(o not in generator.lookup for o in origins):
        raise ValueError('unknown origin')
    stack = [generator.lookup[o] for o in origins]
    seen = set(stack)
    while stack:
        i = stack.pop()
        for j, _ in generator.rows[i]:
            if j not in seen:
                seen.add(j)
                stack.append(j)
    return frozenset(generator.states[i] for i in seen)
