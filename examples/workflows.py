"""Reproducible examples for sparse jump process analysis."""
from math import exp, expm1, isclose, log
from jumpbasin import (Generator, Path, Phase, Rate, classes, compare_schedules, evolve, evolve_schedule,
                       expected_flows, expected_reward, first_passage, fit_observed, landmarks,
                       occupation_fraction, path_likelihood, path_statistics, reachable, scheduled_likelihood,
                       scheduled_passage, simulate, stationary)


def one_way(rate=2):
    return Generator(('work', 'ready'), (Rate('work', 'ready', rate),))


def transient():
    """Compare transient mass and occupation with the exponential solution."""
    result = evolve(one_way(), 'work', 2)
    assert abs(result.probabilities()['work'] - exp(-4)) < 1e-12
    expected = -expm1(-4) / 2
    assert 0 <= expected - result.occupation()['work'] + 1e-14 <= result.occupancy_error + 1e-14
    assert abs(sum(pair[0] for pair in occupation_fraction(result).values()) - 1) < 1e-9
    return result


def passages():
    """Bound the probability and restricted mean of first entry."""
    result = first_passage(one_way(), 'work', ('ready',), 2)
    lo, hi = result.interval
    assert lo - 1e-14 <= -expm1(-4) <= hi + 1e-14
    assert abs(result.restricted_mean[0] + expm1(-4) / 2) < 1e-9
    return result


def chronology():
    """Apply two noncommuting phases and compare chronological outcomes."""
    model = one_way()
    back = Generator(model.states, (Rate('ready', 'work', 1),))
    early = (Phase(1, model), Phase(1, back))
    late = tuple(reversed(early))
    result = evolve_schedule(early, 'work')
    assert isclose(result.total.terminal[1], -expm1(-2) * exp(-1), abs_tol=1e-9)
    assert scheduled_passage(early, 'work', ('ready',)).interval[0] > .86
    return compare_schedules(early, late, 'work')


def spatial_flow():
    """Account for jump flow and signed rewards using physical occupation."""
    model = one_way()
    result = evolve(model, 'work', 1.5)
    flows = expected_flows(model, result)
    reward = expected_reward(result, {'work': 2, 'ready': -1})
    assert isclose(flows['work', 'ready'][0], -expm1(-3), abs_tol=1e-9)
    expected = 1.5 * (-expm1(-3)) - 1.5
    assert reward[1][0] - 1e-14 <= expected <= reward[1][1] + 1e-14
    return flows, reward


def communicating():
    """Solve a unique closed class and detect a chain with two closed classes."""
    model = Generator(('x', 'y', 'z'), (Rate('x', 'y', 2), Rate('y', 'x', 1), Rate('z', 'x', 3)))
    mass, error = stationary(model)
    assert isclose(mass['x'], 1 / 3) and isclose(mass['y'], 2 / 3) and mass['z'] == 0 and error < 1e-13
    assert set(reachable(model, ('z',))) == set(model.states)
    isolated = Generator(('x', 'y'), ())
    try:
        stationary(isolated)
    except ValueError:
        return classes(model), mass, error
    raise AssertionError('multiple closed classes accepted as unique')


def physical_trace():
    """Replay a seeded jump path and distinguish physical jumps from occupation."""
    model = one_way()
    path = simulate(model, 'work', 9, 3)
    assert path == simulate(model, 'work', 9, 3) and len(path.events) == 1
    dwell, counts = path_statistics(path)
    assert counts['work', 'ready'] == 1 and isclose(sum(dwell.values()), 9)
    assert isclose(path_likelihood(model, path), log(2) - 2 * dwell['work'])
    return path, dwell


def fitted_rates():
    """Estimate rate from jumps and censoring while preserving unobserved states."""
    base = Generator(('x', 'y', 'z'), (Rate('x', 'y', 9), Rate('z', 'x', 2)))
    observations = (Path('x', 3, ((1, 'y'),)), Path('x', 2, ()))
    fitted, unseen = fit_observed(base, observations)
    assert unseen == ('z',) and isclose(fitted.exits[0], 1 / 3) and fitted.exits[2] == 2
    return fitted, unseen


def exact_boundary():
    """Score a recorded jump against the new phase at a switch time."""
    model = (Phase(1, one_way(2)), Phase(1, one_way(4)))
    evidence = scheduled_likelihood(model, Path('work', 2, ((1, 'ready'),)))
    assert isclose(evidence, -2 + log(4))
    return evidence


def checkpoints():
    """Return labeled horizon probabilities in caller order."""
    model = one_way()
    result = landmarks(model, 'work', (1, .5, 1))
    assert result[0] == result[-1] and result[0][1] >= result[1][1]
    assert abs(result[-1][0]['work'] - exp(-2)) < 1e-9
    return result


def tiny_rate():
    """Preserve finite occupation when a jump mean rounds to zero."""
    result = evolve(one_way(5e-324), 'work', 0.1)
    assert result.occupied == (0.1, 0.0) and result.terminal == (1.0, 0.0)
    return result


def window_budget():
    """Refuse work before opening more Poisson windows than permitted."""
    try:
        evolve(one_way(), 'work', 100, max_windows=1)
    except ValueError as error:
        return str(error)
    raise AssertionError('window budget ignored')



def _snapshot_generator():
    from jumpbasin import Generator, Rate

    return Generator(('ready', 'done'), (Rate('ready', 'done', .7),))


def snapshot_likelihood():
    from math import exp, expm1
    from jumpbasin import Snapshot, SnapshotPath, smooth_snapshots

    report = smooth_snapshots(_snapshot_generator(), SnapshotPath('ready', (Snapshot(2, 'done'),)))
    expected = -expm1(-1.4)
    assert abs(exp(report.log_likelihood) - expected) < 1e-10
    return report.log_likelihood, report.log_likelihood_upper


def conditional_dwell():
    from math import expm1
    from jumpbasin import Snapshot, SnapshotPath, smooth_snapshots

    report = smooth_snapshots(_snapshot_generator(), SnapshotPath('ready', (Snapshot(2, 'done'),)))
    expected = 1 / .7 - 2 / expm1(1.4)
    assert abs(report.dwell[0][0] - expected) < 1e-10 and abs(report.jumps[0][0] - 1) < 1e-10
    return report.dwell, report.jumps


def snapshot_smoothing():
    from math import expm1
    from jumpbasin import Snapshot, SnapshotPath, smooth_snapshots

    path = SnapshotPath('ready', (Snapshot(1, {'ready': 1, 'done': 1}), Snapshot(2, 'done')))
    report = smooth_snapshots(_snapshot_generator(), path)
    assert abs(report.smoothed[0][1] - expm1(-.7) / expm1(-1.4)) < 1e-10
    return report.smoothed


def grouped_snapshot_fit():
    from math import log
    from jumpbasin import Generator, Rate, RateGroup, Snapshot, SnapshotPath, fit_snapshots

    generator = Generator(('a', 'b', 'done'), (Rate('a', 'done', .3), Rate('b', 'done', .3)))
    paths = (SnapshotPath('a', (Snapshot(1, 'done'),), 3), SnapshotPath('b', (Snapshot(1, 'b'),), 2))
    group = RateGroup((('a', 'done'), ('b', 'done')))
    report = fit_snapshots(generator, paths, (group,), iterations=24)
    assert abs(report.steps[-1].group_rates[0] + log(.4)) < 3e-6
    return report.steps[-1].group_rates, report.stop

def periodic_batch():
    """Distributed periodic batches keep one phase across arbitrary cut points."""
    from jumpbasin.periodic_batch import (
        BatchSegment,
        PeriodicQuery,
        PeriodicSchedule,
        route_periodic_queries,
        run_partition,
    )

    outgoing = one_way(0.8)
    returning = Generator(
        ("work", "ready"), (Rate("ready", "work", 1.2),)
    )
    schedule = PeriodicSchedule(
        "workflow-periodic",
        (Phase(0.7, outgoing), Phase(0.3, returning)),
    )
    points = (
        ("p0", 0, 0.25),
        ("p1", 1, 0.8),
        ("p2", 2, 0.1),
        ("p3", 3, 0.25),
        ("p4", 5, 0.75),
        ("p5", 6, 0.5),
    )

    cuts = ((0.0, 2.3, "batch-a0"), (2.3, 7.6, "batch-a1"))
    segments = [BatchSegment(segment_id, schedule, start, end)
                for start, end, segment_id in cuts]
    queries = route_periodic_queries(
        segments, points, probability_tolerance=1e-10, occupancy_tolerance=1e-8
    )
    partitioned = run_partition(
        segments, queries, "work", shuffle_reports=True, seed=20261211
    )
    assert all(answer.valid for answer in partitioned.answers)

    whole = [BatchSegment("whole", schedule, 0.0, 7.6)]
    whole_queries = route_periodic_queries(
        whole, points, probability_tolerance=1e-10, occupancy_tolerance=1e-8
    )
    centralized_shape = run_partition(whole, whole_queries, "work")
    for answer, reference in zip(partitioned.answers, centralized_shape.answers):
        assert all(isclose(x, y, abs_tol=1e-11)
                   for x, y in zip(answer.probability, reference.probability))
        assert all(isclose(x, y, abs_tol=1e-9)
                   for x, y in zip(answer.occupancy, reference.occupancy))
        assert answer.probability_interval[0][0] <= answer.probability[0]
        assert answer.occupancy_interval[1][1] >= answer.occupancy[1]

    tight_segment = BatchSegment("tight", schedule, 0.0, 1.0)
    tight_query = PeriodicQuery(
        "tight", "tight", 0, 0.25,
        probability_tolerance=1e-30, occupancy_tolerance=1e-30,
    )
    tight = run_partition([tight_segment], [tight_query], "work").answers[0]
    assert not tight.probability_valid and not tight.occupancy_valid
    assert tight.probability_interval and tight.occupancy_interval

    tiny_rate = 1e-9
    cycles = 10**9
    long_schedule = PeriodicSchedule(
        "tiny-long", (Phase(1.0, one_way(tiny_rate)),)
    )
    long_segment = BatchSegment(
        "long", long_schedule, 0.0, float(cycles) + 1.0
    )
    long_query = PeriodicQuery(
        "long", "long", cycles, 0.0,
        probability_tolerance=1e-8, occupancy_tolerance=1e-6,
    )
    long_answer = run_partition(
        [long_segment], [long_query], "work"
    ).answers[0]
    assert long_answer.valid
    assert isclose(
        long_answer.occupancy[1],
        (tiny_rate * cycles + expm1(-tiny_rate * cycles)) / tiny_rate,
        rel_tol=1e-9,
        abs_tol=1e-3,
    )
    return {
        "queries": len(partitioned.answers),
        "first_probability": partitioned.answers[0].probability,
        "cut_consistency": "two mid-cycle cuts match uncut timeline",
        "tight_reading_invalid": tight.valid is False,
        "long_ready_occupation": long_answer.occupancy[1],
    }


WORKFLOWS = (transient, passages, chronology, spatial_flow, communicating, physical_trace,
             fitted_rates, exact_boundary, checkpoints, tiny_rate, window_budget)

WORKFLOWS += (snapshot_likelihood, conditional_dwell, snapshot_smoothing, grouped_snapshot_fit,)
WORKFLOWS += (periodic_batch,)

def main():
    from argparse import ArgumentParser
    choices = {workflow.__name__.replace('_', '-'): workflow for workflow in WORKFLOWS}
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('workflow', choices=(*choices, 'all'), default='all', nargs='?')
    selected = parser.parse_args().workflow
    cases = choices if selected == 'all' else {selected: choices[selected]}
    for label, run in cases.items():
        print(label, run())


if __name__ == '__main__':
    main()
