"""Tests for the distributed periodic-batch query subsystem."""

import math
import random
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from jumpbasin import Generator, Phase, Rate, evolve_schedule  # noqa: E402
from jumpbasin.periodic_batch import (  # noqa: E402
    BatchSegment,
    PeriodicQuery,
    PeriodicSchedule,
    ReplyAggregator,
    intersect_query_answers,
    route_periodic_queries,
    run_partition,
)


def one_way(rate: float) -> Generator:
    return Generator(("work", "ready"), (Rate("work", "ready", rate),))


def two_phase_schedule() -> PeriodicSchedule:
    fast_out = one_way(0.8)
    back = Generator(("work", "ready"), (Rate("ready", "work", 1.2),))
    return PeriodicSchedule(
        "two-phase",
        (Phase(0.7, fast_out), Phase(0.3, back)),
    )


POINTS = (
    ("q0", 0, 0.25),
    ("q1", 1, 0.8),
    ("q2", 2, 0.1),
    ("q3", 3, 0.25),
    ("q4", 5, 0.75),
    ("q5", 6, 0.5),
)


class PeriodicBatchTests(unittest.TestCase):
    def test_analytic_constant_cycle_and_certified_interval(self) -> None:
        rate = 1e-9
        cycles = 10**6
        schedule = PeriodicSchedule("constant", (Phase(1.0, one_way(rate)),))
        segment = BatchSegment("only", schedule, 0.0, float(cycles) + 1.0)
        query = PeriodicQuery(
            "analytic",
            "only",
            cycles,
            0.5,
            probability_tolerance=1e-10,
            occupancy_tolerance=1e-7,
        )
        result = run_partition([segment], [query], "work")
        answer = result.answers[0]

        total_time = cycles + 0.5
        mean = rate * total_time
        p_work = math.exp(-mean)
        p_ready = -math.expm1(-mean)
        work_time = -math.expm1(-mean) / rate
        ready_time = (mean + math.expm1(-mean)) / rate

        self.assertTrue(answer.valid)
        self.assertTrue(answer.probability_valid)
        self.assertTrue(answer.occupancy_valid)
        self.assertAlmostEqual(answer.probability[0], p_work, delta=1e-12)
        self.assertAlmostEqual(answer.probability[1], p_ready, delta=1e-12)
        self.assertAlmostEqual(answer.occupancy[0], work_time, delta=1e-6)
        self.assertAlmostEqual(answer.occupancy[1], ready_time, delta=1e-6)

        # The published envelopes are ordered and non-empty.
        for low, high in answer.probability_interval:
            self.assertLessEqual(low, high)
        for low, high in answer.occupancy_interval:
            self.assertLessEqual(low, high)

    def test_recut_partitions_preserve_phase_and_shuffled_replies(self) -> None:
        schedule = two_phase_schedule()
        whole = [BatchSegment("whole", schedule, 0.0, 7.6)]
        whole_queries = route_periodic_queries(
            whole, POINTS, probability_tolerance=1e-10, occupancy_tolerance=1e-8
        )
        reference = run_partition(whole, whole_queries, "work")

        cuts_a = ((0.0, 2.3, "A0"), (2.3, 7.6, "A1"))
        segments_a = [
            BatchSegment(segment_id, schedule, start, end)
            for start, end, segment_id in cuts_a
        ]
        queries_a = route_periodic_queries(
            segments_a, POINTS, probability_tolerance=1e-10, occupancy_tolerance=1e-8
        )
        result_a = run_partition(
            segments_a, queries_a, "work", shuffle_reports=True, seed=7
        )

        cuts_b = (
            (0.0, 1.7, "B0"),
            (1.7, 4.2, "B1"),
            (4.2, 7.6, "B2"),
        )
        segments_b = [
            BatchSegment(segment_id, schedule, start, end)
            for start, end, segment_id in cuts_b
        ]
        queries_b = route_periodic_queries(
            segments_b, POINTS, probability_tolerance=1e-10, occupancy_tolerance=1e-8
        )
        result_b = run_partition(
            segments_b, queries_b, "work", shuffle_reports=True, seed=11
        )

        self.assertEqual(
            [q.segment_id for q in queries_a],
            ["A0", "A0", "A0", "A1", "A1", "A1"],
        )
        self.assertEqual(
            [q.segment_id for q in queries_b],
            ["B0", "B1", "B1", "B1", "B2", "B2"],
        )

        for ref, a, b in zip(reference.answers, result_a.answers, result_b.answers):
            self.assertTrue(a.valid, a.to_dict())
            self.assertTrue(b.valid, b.to_dict())
            for index in range(2):
                self.assertAlmostEqual(
                    a.probability[index], ref.probability[index], delta=1e-12
                )
                self.assertAlmostEqual(
                    b.probability[index], ref.probability[index], delta=1e-12
                )
                self.assertAlmostEqual(
                    a.occupancy[index], ref.occupancy[index], delta=1e-9
                )
                self.assertAlmostEqual(
                    b.occupancy[index], ref.occupancy[index], delta=1e-9
                )
                # Every independently cut report's published envelope contains
                # the uncut-timeline reading at the same physical point.
                self.assertLessEqual(
                    a.probability_interval[index][0], ref.probability[index]
                )
                self.assertGreaterEqual(
                    a.probability_interval[index][1], ref.probability[index]
                )
                self.assertLessEqual(
                    b.probability_interval[index][0], ref.probability[index]
                )
                self.assertGreaterEqual(
                    b.probability_interval[index][1], ref.probability[index]
                )
                self.assertLessEqual(
                    a.occupancy_interval[index][0], ref.occupancy[index]
                )
                self.assertGreaterEqual(
                    a.occupancy_interval[index][1], ref.occupancy[index]
                )
                self.assertLessEqual(
                    b.occupancy_interval[index][0], ref.occupancy[index]
                )
                self.assertGreaterEqual(
                    b.occupancy_interval[index][1], ref.occupancy[index]
                )

            # Both independent batch cuts enclose the single-partition reading,
            # and their intersected envelope is still non-empty.
            for index in range(2):
                self.assertGreaterEqual(
                    a.probability_interval[index][0],
                    ref.probability_interval[index][0] - 1e-15,
                )
                self.assertLessEqual(
                    a.probability_interval[index][1],
                    ref.probability_interval[index][1] + 1e-15,
                )
            probability_interval, occupancy_interval = intersect_query_answers(
                [a, b, ref]
            )
            for index in range(2):
                self.assertLessEqual(
                    probability_interval[index][0],
                    ref.probability[index] + 1e-15,
                )
                self.assertGreaterEqual(
                    probability_interval[index][1],
                    ref.probability[index] - 1e-15,
                )
                self.assertLessEqual(
                    occupancy_interval[index][0],
                    ref.occupancy[index] + 1e-9,
                )
                self.assertGreaterEqual(
                    occupancy_interval[index][1],
                    ref.occupancy[index] - 1e-9,
                )

        # An independent aggregator receiving reports in reverse order returns
        # packets by query id rather than arrival position.
        aggregator = ReplyAggregator(schedule.schedule_id)
        for report in reversed(result_a.reports):
            aggregator.add_report(report)
        ordered = aggregator.answers([point[0] for point in POINTS])
        self.assertEqual(
            [answer.query_id for answer in ordered],
            [point[0] for point in POINTS],
        )
        self.assertEqual(ordered[0].probability, result_a.answers[0].probability)

    def test_independent_endpoint_handoff_and_reverse_packets(self) -> None:
        from jumpbasin.periodic_batch import BatchWorker, Handoff

        schedule = two_phase_schedule()
        segments = [
            BatchSegment("endpoint-0", schedule, 0.0, 2.3),
            BatchSegment("endpoint-1", schedule, 2.3, 7.6),
        ]
        queries = route_periodic_queries(
            segments, POINTS, probability_tolerance=1e-10, occupancy_tolerance=1e-8
        )
        first_queries = [q for q in queries if q.segment_id == "endpoint-0"]
        second_queries = [q for q in queries if q.segment_id == "endpoint-1"]

        worker0 = BatchWorker(segments[0], first_queries).prepare()
        worker1 = BatchWorker(segments[1], second_queries).prepare()
        handoff = Handoff.initial(schedule.states, "work")
        report0 = worker0.run(handoff)
        report1 = worker1.run(report0.next_handoff)

        aggregator = ReplyAggregator(schedule.schedule_id)
        aggregator.add_report(report1)  # packets arrive out of order
        aggregator.add_report(report0)

        self.assertEqual(
            [answer.query_id for answer in aggregator.answers([q.id for q in queries])],
            [point[0] for point in POINTS],
        )
        for report in (report0, report1):
            self.assertTrue(all(answer.valid for answer in report.query_answers))
            self.assertTrue(report.next_handoff.probability_error)
        merged = aggregator.merge_point(
            schedule.schedule_id, report1.query_answers[0].physical_time
        )
        self.assertEqual(len(merged[0]), len(schedule.states))

    def test_random_partitions_match_chronological_evolution(self) -> None:
        rng = random.Random(20261211)
        for case in range(24):
            state_count = rng.choice((2, 3, 4))
            states = tuple(f"s{i}" for i in range(state_count))
            edges = []
            for source in range(state_count):
                for target in range(state_count):
                    if source != target and rng.random() < 0.5:
                        edges.append(
                            Rate(
                                states[source],
                                states[target],
                                rng.uniform(0.05, 2.0),
                            )
                        )
            if not edges:
                edges = [Rate(states[0], states[1], 0.5)]

            phase_count = rng.randint(1, 4)
            phases = []
            for _ in range(phase_count):
                duration = rng.uniform(0.15, 0.9)
                chosen = rng.sample(
                    edges,
                    min(len(edges), rng.randint(1, min(5, len(edges)))),
                )
                phases.append(Phase(duration, Generator(states, tuple(chosen))))
            cycle_length = sum(phase.duration for phase in phases)

            schedule = PeriodicSchedule(f"random-{case}", tuple(phases))
            cycles = rng.randint(0, 4)
            phase_time = rng.random() * cycle_length * 0.999
            query_time = cycles * cycle_length + phase_time
            horizon = query_time + cycle_length + 1.0

            segment_count = rng.randint(1, 3)
            cut_points = [0.0]
            cut_points.extend(
                sorted(
                    rng.uniform(0.1, horizon - 0.1)
                    for _ in range(segment_count - 1)
                )
            )
            cut_points.append(horizon)
            segments = [
                BatchSegment(
                    f"random-{case}-{index}",
                    schedule,
                    cut_points[index],
                    cut_points[index + 1],
                )
                for index in range(segment_count)
            ]
            queries = route_periodic_queries(
                segments,
                [("random", cycles, phase_time)],
                probability_tolerance=1e-9,
                occupancy_tolerance=1e-7,
            )
            answer = run_partition(
                segments,
                queries,
                states[0],
                shuffle_reports=case % 2 == 0,
                seed=case,
            ).answers[0]

            reference_phases = []
            for _ in range(cycles):
                reference_phases.extend(phases)
            remaining = phase_time
            for phase in phases:
                if remaining <= 1e-15:
                    break
                if remaining >= phase.duration:
                    reference_phases.append(phase)
                    remaining -= phase.duration
                else:
                    reference_phases.append(Phase(remaining, phase.generator))
                    break
            reference = evolve_schedule(
                tuple(reference_phases),
                states[0],
                tolerance=1e-12,
                max_windows=4096,
            ).total

            self.assertTrue(answer.valid, case)
            self.assertLess(
                max(
                    abs(x - y)
                    for x, y in zip(answer.probability, reference.terminal)
                ),
                1e-7,
                case,
            )
            self.assertLess(
                max(
                    abs(x - y)
                    for x, y in zip(answer.occupancy, reference.occupied)
                ),
                1e-6,
                case,
            )

    def test_unreachable_absolute_bound_marks_only_requested_reading_invalid(self) -> None:
        schedule = PeriodicSchedule("tight", (Phase(1.0, one_way(0.5)),))
        segment = BatchSegment("b", schedule, 0.0, 2.0)
        probability_query = PeriodicQuery(
            "p-tight", "b", 1, 0.25, probability_tolerance=1e-20,
            occupancy_tolerance=1e-6,
        )
        occupancy_query = PeriodicQuery(
            "o-tight", "b", 1, 0.25, probability_tolerance=1e-8,
            occupancy_tolerance=1e-20,
        )
        result = run_partition(
            [segment], [probability_query, occupancy_query], "work"
        )
        p_answer, o_answer = result.answers
        self.assertFalse(p_answer.probability_valid)
        self.assertTrue(p_answer.occupancy_valid)
        self.assertFalse(p_answer.valid)
        self.assertTrue(o_answer.probability_valid)
        self.assertFalse(o_answer.occupancy_valid)
        self.assertFalse(o_answer.valid)
        # The central calculation and intervals are still returned.
        self.assertEqual(len(p_answer.probability_interval), 2)
        self.assertEqual(len(o_answer.occupancy_interval), 2)

    def test_tiny_rate_long_term_accumulation(self) -> None:
        rate = 1e-12
        cycles = 10**12
        schedule = PeriodicSchedule("tiny-long", (Phase(1.0, one_way(rate)),))
        segment = BatchSegment("b", schedule, 0.0, float(cycles) + 1.0)
        query = PeriodicQuery(
            "tiny", "b", cycles, 0.25,
            probability_tolerance=1e-8,
            occupancy_tolerance=1e-2,
        )
        started = time.perf_counter()
        answer = run_partition([segment], [query], "work").answers[0]
        elapsed = time.perf_counter() - started

        total_time = cycles + 0.25
        mean = rate * total_time
        self.assertAlmostEqual(answer.probability[1], -math.expm1(-mean), delta=1e-10)
        # Long cumulative residence in the rare destination is O(rate*N^2).
        expected_ready_time = (mean + math.expm1(-mean)) / rate
        self.assertTrue(
            math.isclose(
                answer.occupancy[1],
                expected_ready_time,
                rel_tol=1e-10,
                abs_tol=1e-3,
            ),
            (answer.occupancy[1], expected_ready_time),
        )
        self.assertGreater(answer.occupancy[1], 1e11)
        self.assertTrue(answer.valid)
        # Binary lifting handles 10^12 cycles in a small constant number of
        # matrix rounds; this guard is deliberately generous for shared CI.
        self.assertLess(elapsed, 5.0)

    def test_log_scale_runtime_growth(self) -> None:
        schedule = PeriodicSchedule("scale", (Phase(1.0, one_way(1e-9)),))
        timings = []
        for cycles in (10**3, 10**6):
            segment = BatchSegment("b", schedule, 0.0, float(cycles) + 1.0)
            query = PeriodicQuery("scale", "b", cycles, 0.5)
            started = time.perf_counter()
            run_partition([segment], [query], "work")
            timings.append(time.perf_counter() - started)
        # Fixed dimensions/query count: increasing N by 1000x changes only
        # about ten additional binary rounds, not N iterations.
        self.assertLess(timings[1], 2.0)
        self.assertLess(timings[1], max(0.25, 20.0 * timings[0]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
