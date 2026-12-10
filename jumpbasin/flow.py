"""Expected physical jump counts from residence time and source rates."""
def expected_flows(generator, evolution):
    if generator.states != evolution.states:
        raise ValueError('state-axis mismatch')
    return {(edge.source, edge.target): (edge.value * evolution.occupied[generator.lookup[edge.source]],
                                       edge.value * evolution.occupancy_error)
            for edge in generator.transitions}
