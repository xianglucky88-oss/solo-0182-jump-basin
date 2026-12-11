"""Distributed periodic CTMC batches with logarithmic-time cycle compression.

The module implements the batch protocol described by the long-horizon
periodic schedule task:

* a physical schedule is one repeating cycle of :class:`~jumpbasin.schedule.Phase`
  objects;
* a batch owns one contiguous segment of that physical timeline and only sees
  the periodic timetable for that segment;
* query coordinates are canonical ``(completed_cycles, phase_time)`` pairs, so a
  batch boundary may fall inside a cycle without resetting the phase;
* a batch pre-plans all queries routed to it and compresses repeated cycles by
  binary exponentiation of a paired transition/occupation operator;
* every answer carries conservative per-state probability and cumulative
  occupation envelopes and explicit validity flags against the caller's absolute
  tolerances;
* reports may be fed to :class:`ReplyAggregator` in any arrival order.

The numerical core uses ``decimal`` at a precision selected from the requested
tolerances and the largest queried cycle count.  Matrix dimensions, phase count
and query count are treated as fixed in the complexity statement; one query or
segment therefore costs ``O(log N)`` fixed-size matrix operations, which is
within the required ``O(log**2 N)`` end-to-end bound.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, getcontext, localcontext
from collections.abc import Mapping, Sequence
from typing import Any

from .distribution import distribution
from .generators import Generator
from .schedule import Phase

# Decimal is used for the periodic operator envelope.  The existing float
# library remains unchanged; public readings are converted back to float.
getcontext().prec = max(getcontext().prec, 90)

_ZERO = Decimal(0)
_ONE = Decimal(1)


# ---------------------------------------------------------------------------
# Basic decimal and matrix helpers
# ---------------------------------------------------------------------------


def dec(value: Any) -> Decimal:
    """Convert a caller value to Decimal without going through binary float."""
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):
        return Decimal(int(value))
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        # str(float) gives the shortest decimal that identifies the input.
        return Decimal(str(value))
    if isinstance(value, str):
        return Decimal(value)
    raise TypeError(f"cannot convert {type(value).__name__!r} to Decimal")


def as_float(value: Decimal) -> float:
    try:
        return float(value)
    except OverflowError:
        return math.copysign(math.inf, value)


def zero_matrix(size: int) -> tuple[tuple[Decimal, ...], ...]:
    return tuple(tuple(_ZERO for _ in range(size)) for _ in range(size))


def identity_matrix(size: int) -> tuple[tuple[Decimal, ...], ...]:
    result = zero_matrix(size)
    return tuple(tuple(_ONE if i == j else _ZERO for j in range(size)) for i in range(size))


def scale_matrix(
    matrix: tuple[tuple[Decimal, ...], ...], factor: Decimal
) -> tuple[tuple[Decimal, ...], ...]:
    return tuple(tuple(value * factor for value in row) for row in matrix)


def add_matrices(
    a: tuple[tuple[Decimal, ...], ...],
    b: tuple[tuple[Decimal, ...], ...],
) -> tuple[tuple[Decimal, ...], ...]:
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(len(a[i])))
        for i in range(len(a))
    )


def multiply_matrices(
    a: tuple[tuple[Decimal, ...], ...],
    b: tuple[tuple[Decimal, ...], ...],
) -> tuple[tuple[Decimal, ...], ...]:
    size = len(a)
    return tuple(
        tuple(
            sum((a[i][k] * b[k][j] for k in range(size)), _ZERO)
            for j in range(size)
        )
        for i in range(size)
    )


def multiply_vector(
    vector: Sequence[Decimal],
    matrix: tuple[tuple[Decimal, ...], ...],
) -> tuple[Decimal, ...]:
    size = len(vector)
    return tuple(
        sum((vector[i] * matrix[i][j] for i in range(size)), _ZERO)
        for j in range(size)
    )


@dataclass(slots=True)
class OperatorPair:
    """A transition operator and its integrated occupation operator.

    For a row distribution ``m`` at the beginning of an interval:

    * ``m * transition`` is the terminal state distribution;
    * ``m * occupation`` is the vector of expected state residence times in
      that interval.

    ``error_transition`` and ``error_occupation`` are conservative infinity-norm
    bounds on the difference between the stored approximations and the exact
    interval operators.
    """

    transition: tuple[tuple[Decimal, ...], ...]
    occupation: tuple[tuple[Decimal, ...], ...]
    duration: Decimal
    error_transition: Decimal
    error_occupation: Decimal


def identity_pair(size: int) -> OperatorPair:
    return OperatorPair(
        identity_matrix(size), zero_matrix(size), _ZERO, _ZERO, _ZERO
    )


# ---------------------------------------------------------------------------
# Public schedule, segment and query objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PeriodicSchedule:
    """A repeating cycle of chronological phases on one state axis."""

    schedule_id: str
    phases: tuple[Phase, ...]
    cycle_origin: float = 0.0
    cycle_length: Decimal = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.schedule_id, str) or not self.schedule_id:
            raise ValueError("schedule_id must be a non-empty string")
        phases = tuple(self.phases)
        if not 1 <= len(phases) <= 1024:
            raise ValueError("a periodic schedule needs 1..1024 phases")
        states = phases[0].generator.states
        for phase in phases:
            if phase.generator.states != states:
                raise ValueError("periodic phases must share one state axis")
        length = sum((dec(phase.duration) for phase in phases), _ZERO)
        if length <= 0:
            raise ValueError("cycle length must be positive")
        object.__setattr__(self, "phases", phases)
        object.__setattr__(self, "cycle_length", length)

    @property
    def states(self) -> tuple[str, ...]:
        return self.phases[0].generator.states

    @property
    def origin_decimal(self) -> Decimal:
        return dec(self.cycle_origin)

    def time_decimal(self, completed_cycles: int, phase_time: float) -> Decimal:
        if type(completed_cycles) is not int or completed_cycles < 0:
            raise ValueError("completed_cycles must be a non-negative integer")
        phase = dec(phase_time)
        if phase < _ZERO or phase >= self.cycle_length:
            raise ValueError(
                "phase_time must satisfy 0 <= phase_time < cycle_length"
            )
        return self.origin_decimal + Decimal(completed_cycles) * self.cycle_length + phase

    def time_float(self, completed_cycles: int, phase_time: float) -> float:
        return as_float(self.time_decimal(completed_cycles, phase_time))

    def point_at_stage(
        self,
        completed_cycles: int,
        stage: int,
        offset: float = 0.0,
    ) -> float:
        """Return the cycle-internal time at a phase start plus an offset."""
        if type(stage) is not int or not 0 <= stage < len(self.phases):
            raise ValueError("stage is out of range")
        phase = self.phases[stage]
        offset_dec = dec(offset)
        if offset_dec < _ZERO or offset_dec > dec(phase.duration):
            raise ValueError("stage offset is outside its phase duration")
        return float(
            sum((dec(p.duration) for p in self.phases[:stage]), _ZERO)
            + offset_dec
        )


@dataclass(frozen=True, slots=True)
class SegmentPosition:
    """Physical location of a batch segment in the common cycle coordinate."""

    segment_id: str
    schedule_id: str
    start_time: float
    end_time: float
    start_cycle: int
    start_phase: float
    end_cycle: int
    end_phase: float
    cycle_length: float

    @classmethod
    def create(
        cls,
        segment_id: str,
        schedule: PeriodicSchedule,
        start_time: float | int | Decimal,
        end_time: float | int | Decimal,
    ) -> "SegmentPosition":
        start = dec(start_time)
        end = dec(end_time)
        if end <= start:
            raise ValueError("segment end must be strictly after its start")
        origin = schedule.origin_decimal
        length = schedule.cycle_length

        def locate(moment: Decimal) -> tuple[int, Decimal]:
            relative = moment - origin
            cycle = int(relative // length)
            phase = relative - cycle * length
            # Decimal floor division is exact for positive values; normalise a
            # possible last-digit rounding at an exact boundary.
            if phase >= length:
                cycle += 1
                phase -= length
            return cycle, phase

        start_cycle, start_phase = locate(start)
        end_cycle, end_phase = locate(end)
        return cls(
            segment_id=segment_id,
            schedule_id=schedule.schedule_id,
            start_time=as_float(start),
            end_time=as_float(end),
            start_cycle=start_cycle,
            start_phase=as_float(start_phase),
            end_cycle=end_cycle,
            end_phase=as_float(end_phase),
            cycle_length=as_float(length),
        )


@dataclass(frozen=True, slots=True)
class BatchSegment:
    """One batch's local periodic timetable and its physical interval."""

    id: str
    schedule: PeriodicSchedule
    start_time: float
    end_time: float
    position: SegmentPosition = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("segment id must be a non-empty string")
        if not isinstance(self.schedule, PeriodicSchedule):
            raise ValueError("segment requires a PeriodicSchedule")
        position = SegmentPosition.create(
            self.id, self.schedule, self.start_time, self.end_time
        )
        object.__setattr__(self, "position", position)


@dataclass(frozen=True, slots=True)
class PeriodicQuery:
    """A query addressed by segment, completed cycles and cycle-internal time."""

    id: str
    segment_id: str
    cycles: int = 0
    phase: float = 0.0
    probability_tolerance: float = 1e-8
    occupancy_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("query id must be a non-empty string")
        if not isinstance(self.segment_id, str) or not self.segment_id:
            raise ValueError("segment_id must be a non-empty string")
        if type(self.cycles) is not int or self.cycles < 0:
            raise ValueError("cycles must be a non-negative integer")
        phase = float(self.phase)
        if not math.isfinite(phase) or phase < 0.0:
            raise ValueError("phase must be a finite non-negative time")
        for name, value in (
            ("probability_tolerance", self.probability_tolerance),
            ("occupancy_tolerance", self.occupancy_tolerance),
        ):
            value_float = float(value)
            if not math.isfinite(value_float) or value_float <= 0.0:
                raise ValueError(f"{name} must be a finite positive absolute bound")
        object.__setattr__(self, "phase", phase)
        object.__setattr__(
            self, "probability_tolerance", float(self.probability_tolerance)
        )
        object.__setattr__(
            self, "occupancy_tolerance", float(self.occupancy_tolerance)
        )

    @classmethod
    def at_stage(
        cls,
        schedule: PeriodicSchedule,
        query_id: str,
        segment_id: str,
        cycles: int,
        stage: int,
        offset: float = 0.0,
        probability_tolerance: float = 1e-8,
        occupancy_tolerance: float = 1e-6,
    ) -> "PeriodicQuery":
        phase = schedule.point_at_stage(cycles, stage, offset)
        return cls(
            query_id,
            segment_id,
            cycles=cycles,
            phase=phase,
            probability_tolerance=probability_tolerance,
            occupancy_tolerance=occupancy_tolerance,
        )


@dataclass(frozen=True, slots=True)
class QueryAnswer:
    """Certified answer for one periodic query."""

    query_id: str
    segment_id: str
    schedule_id: str
    states: tuple[str, ...]
    physical_time: float
    cycles: int
    phase: float
    probability: tuple[float, ...]
    probability_interval: tuple[tuple[float, float], ...]
    probability_error: tuple[float, ...]
    occupancy: tuple[float, ...]
    occupancy_interval: tuple[tuple[float, float], ...]
    occupancy_error: tuple[float, ...]
    probability_tolerance: float
    occupancy_tolerance: float
    probability_valid: bool
    occupancy_valid: bool

    @property
    def valid(self) -> bool:
        return self.probability_valid and self.occupancy_valid

    @property
    def probability_ok(self) -> bool:
        return self.probability_valid

    @property
    def occupancy_ok(self) -> bool:
        return self.occupancy_valid

    @property
    def ok(self) -> bool:
        return self.valid

    def probabilities(self) -> dict[str, float]:
        return dict(zip(self.states, self.probability, strict=True))

    def occupations(self) -> dict[str, float]:
        return dict(zip(self.states, self.occupancy, strict=True))

    def probability_envelope(self, state: str) -> tuple[float, float]:
        index = self.states.index(state)
        return self.probability_interval[index]

    def occupancy_envelope(self, state: str) -> tuple[float, float]:
        index = self.states.index(state)
        return self.occupancy_interval[index]

    def to_dict(self) -> dict[str, Any]:
        return {
            "query_id": self.query_id,
            "segment_id": self.segment_id,
            "schedule_id": self.schedule_id,
            "states": list(self.states),
            "physical_time": self.physical_time,
            "cycles": self.cycles,
            "phase": self.phase,
            "probability": list(self.probability),
            "probability_interval": [list(pair) for pair in self.probability_interval],
            "probability_error": list(self.probability_error),
            "occupancy": list(self.occupancy),
            "occupancy_interval": [list(pair) for pair in self.occupancy_interval],
            "occupancy_error": list(self.occupancy_error),
            "probability_tolerance": self.probability_tolerance,
            "occupancy_tolerance": self.occupancy_tolerance,
            "probability_valid": self.probability_valid,
            "occupancy_valid": self.occupancy_valid,
            "valid": self.valid,
        }


@dataclass(frozen=True, slots=True)
class Handoff:
    """State probability and global cumulative occupation left by a segment."""

    probability: tuple[float, ...]
    probability_error: tuple[float, ...]
    occupation: tuple[float, ...]
    occupation_error: tuple[float, ...]
    segment_id: str | None = None

    @classmethod
    def initial(
        cls,
        states: Sequence[str],
        initial: str | Mapping[str, float] | Sequence[float],
        probability_error: float | Sequence[float] = 0.0,
    ) -> "Handoff":
        # A generator with no physical edges only supplies the canonical axis;
        # distribution() performs the same label/coordinate conversion used by
        # the rest of jumpbasin.
        mass = distribution(Generator(tuple(states), ()), initial)
        count = len(states)
        if isinstance(probability_error, (int, float)):
            errors = (float(probability_error),) * count
        else:
            errors = tuple(float(value) for value in probability_error)
            if len(errors) != count:
                raise ValueError("probability_error length must match states")
        return cls(
            probability=tuple(float(value) for value in mass),
            probability_error=errors,
            occupation=(0.0,) * count,
            occupation_error=(0.0,) * count,
        )


@dataclass(frozen=True, slots=True)
class BatchStats:
    state_count: int
    phase_windows: int
    series_terms: int
    matrix_compositions: int
    max_query_cycles: int
    precision: int
    prepare_seconds: float
    run_seconds: float


@dataclass(frozen=True, slots=True)
class SegmentReport:
    """All results emitted by one batch endpoint."""

    segment_id: str
    schedule_id: str
    position: SegmentPosition
    states: tuple[str, ...]
    query_answers: tuple[QueryAnswer, ...]
    terminal_probability: tuple[float, ...]
    terminal_probability_interval: tuple[tuple[float, float], ...]
    terminal_probability_error: tuple[float, ...]
    terminal_probability_valid: bool
    segment_occupation: tuple[float, ...]
    segment_occupation_interval: tuple[tuple[float, float], ...]
    segment_occupation_error: tuple[float, ...]
    segment_occupation_valid: bool
    next_handoff: Handoff
    stats: BatchStats

    def answer(self, query_id: str) -> QueryAnswer:
        for answer in self.query_answers:
            if answer.query_id == query_id:
                return answer
        raise KeyError(query_id)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_id": self.segment_id,
            "schedule_id": self.schedule_id,
            "position": asdict(self.position),
            "states": list(self.states),
            "query_answers": [answer.to_dict() for answer in self.query_answers],
            "terminal_probability": list(self.terminal_probability),
            "terminal_probability_interval": [
                list(pair) for pair in self.terminal_probability_interval
            ],
            "terminal_probability_error": list(self.terminal_probability_error),
            "terminal_probability_valid": self.terminal_probability_valid,
            "segment_occupation": list(self.segment_occupation),
            "segment_occupation_interval": [
                list(pair) for pair in self.segment_occupation_interval
            ],
            "segment_occupation_error": list(self.segment_occupation_error),
            "segment_occupation_valid": self.segment_occupation_valid,
            "next_handoff": {
                "probability": list(self.next_handoff.probability),
                "probability_error": list(self.next_handoff.probability_error),
                "occupation": list(self.next_handoff.occupation),
                "occupation_error": list(self.next_handoff.occupation_error),
                "segment_id": self.next_handoff.segment_id,
            },
            "stats": asdict(self.stats),
        }


# ---------------------------------------------------------------------------
# Certified periodic operator engine
# ---------------------------------------------------------------------------


class PeriodicEngine:
    """Build and compose periodic transition/occupation operators in log time."""

    def __init__(
        self,
        schedule: PeriodicSchedule,
        queries: Sequence[PeriodicQuery],
        segment_start: float | int | Decimal,
        segment_end: float | int | Decimal,
        precision: int | None = None,
    ) -> None:
        self.schedule = schedule
        self.queries = tuple(queries)
        self.start = dec(segment_start)
        self.end = dec(segment_end)
        if self.end <= self.start:
            raise ValueError("segment interval must have positive duration")
        self.size = len(schedule.states)
        self.length = schedule.cycle_length
        self.origin = schedule.origin_decimal

        horizon = self.end - self.start
        for query in self.queries:
            moment = schedule.time_decimal(query.cycles, query.phase)
            horizon = max(horizon, moment - self.start)
        horizon = max(horizon, _ZERO)
        span_cycles = int(
            (horizon / self.length).to_integral_value(rounding="ROUND_CEILING")
        ) if horizon > 0 else 0
        digit_count = max(1, len(str(max(1, span_cycles))))

        tightest = min(
            [dec(q.probability_tolerance) for q in self.queries]
            + [dec(q.occupancy_tolerance) for q in self.queries]
            + [Decimal("1e-8")]
        )
        tolerance_digits = max(0, int((-tightest.log10()).to_integral_value(
            rounding="ROUND_CEILING"
        )))
        self.precision = max(
            50,
            int(precision) if precision is not None else 0,
            70 + 2 * digit_count + tolerance_digits + 20,
        )
        # The tail target is deliberately much sharper than the caller's
        # absolute requirement.  In particular, the quadratic worst-case
        # accumulation bound for an operator error over N cycles remains small.
        self.window_tail = Decimal(10) ** (-(self.precision - 25))
        self.windows = 0
        self.series_terms = 0
        self.matrix_compositions = 0
        self._phase_cache: dict[tuple[int, Decimal], OperatorPair] = {}
        self._partial_cache: dict[tuple[Decimal, Decimal], OperatorPair] = {}
        self._physical_cache: dict[tuple[Decimal, Decimal], OperatorPair] = {}
        self._cycle: OperatorPair | None = None
        self.phase_bounds = [_ZERO]
        for phase in schedule.phases:
            self.phase_bounds.append(
                self.phase_bounds[-1] + dec(phase.duration)
            )

    def rounding_guard(self, scale: Decimal | float = _ONE) -> Decimal:
        epsilon = Decimal(10) ** (-(self.precision - 12))
        return (
            Decimal(self.size * self.size + 32)
            * epsilon
            * max(_ONE, dec(scale))
        )

    def compose(self, first: OperatorPair, second: OperatorPair) -> OperatorPair:
        """Compose two consecutive interval pairs.

        With row-vector convention the combined transition is ``A1 A2`` and the
        combined occupation is ``H1 + A1 H2``.  Error bounds use the induced
        infinity norm and the exact row-sum durations of the second interval.
        """
        self.matrix_compositions += 1
        transition = multiply_matrices(first.transition, second.transition)
        second_occupation = multiply_matrices(first.transition, second.occupation)
        occupation = add_matrices(first.occupation, second_occupation)

        first_row_norm = max(
            sum(row, _ZERO) for row in first.transition
        )
        error_transition = (
            first.error_transition
            + first_row_norm * second.error_transition
            + self.rounding_guard()
        )
        error_occupation = (
            first.error_occupation
            + first.error_transition * second.duration
            + first_row_norm * second.error_occupation
            + self.rounding_guard(max(first.duration, second.duration))
        )
        return OperatorPair(
            transition=transition,
            occupation=occupation,
            duration=first.duration + second.duration,
            error_transition=error_transition,
            error_occupation=error_occupation,
        )

    def power_cycles(self, cycle: OperatorPair, count: int) -> OperatorPair:
        """Return the pair for ``count`` identical cycles in O(log count)."""
        if type(count) is not int or count < 0:
            raise ValueError("cycle count must be a non-negative integer")
        result = identity_pair(self.size)
        base = cycle
        remaining = count
        while remaining:
            if remaining & 1:
                result = self.compose(result, base)
            remaining >>= 1
            if remaining:
                base = self.compose(base, base)
        return result

    def window_pair(
        self, generator: Generator, uniformization_rate: Decimal, width: Decimal
    ) -> OperatorPair:
        """Build one uniformly bounded Poisson window with tail evidence."""
        mean = uniformization_rate * width
        # Keep the uniformized kernel sparse: each basis row is swept through
        # the Poisson series rather than repeatedly multiplying dense powers.
        sparse_kernel: list[tuple[tuple[int, Decimal], ...]] = []
        for source, row in enumerate(generator.rows):
            entries: list[tuple[int, Decimal]] = []
            probability_sum = _ZERO
            for target, rate_value in row:
                probability = dec(rate_value) / uniformization_rate
                entries.append((target, probability))
                probability_sum += probability
            virtual_self = _ONE - probability_sum
            if virtual_self < _ZERO and virtual_self > Decimal("-1e-30"):
                virtual_self = _ZERO
            entries.append((source, virtual_self))
            sparse_kernel.append(tuple(entries))

        # Poisson prefix weights and a geometric upper bound on the omitted
        # tail after the last included index.
        weights = [(-mean).exp()]
        last_tail_bound: Decimal | None = None
        for k in range(0, 10_000):
            last_weight = weights[-1]
            next_weight = last_weight * mean / Decimal(k + 1)
            next_ratio = mean / Decimal(k + 2)
            if next_ratio < _ONE:
                tail_bound = next_weight / (_ONE - next_ratio)
                last_tail_bound = tail_bound
                if tail_bound <= self.window_tail:
                    break
            weights.append(next_weight)
        else:  # pragma: no cover - protective limit for pathological inputs
            last_tail_bound = weights[-1]

        # b_k = h * sum_{r=k}^{K} w_r/(r+1).  With the embedded stochastic
        # kernel, sum_s H[i,s] = h * sum_{r=0}^{K} w_r; hence the omitted
        # occupation norm is exactly bounded by h * omitted Poisson mass.
        coefficients = [_ZERO] * len(weights)
        reverse_sum = _ZERO
        for r in range(len(weights) - 1, -1, -1):
            reverse_sum += weights[r] / Decimal(r + 1)
            coefficients[r] = width * reverse_sum

        last_index = len(weights) - 1
        transition_rows: list[tuple[Decimal, ...]] = []
        occupation_rows: list[tuple[Decimal, ...]] = []
        for start_state in range(self.size):
            current = [_ZERO] * self.size
            current[start_state] = _ONE
            transition_row = [_ZERO] * self.size
            occupation_row = [_ZERO] * self.size
            for k, weight in enumerate(weights):
                coefficient = coefficients[k]
                for state in range(self.size):
                    value = current[state]
                    if value != _ZERO:
                        transition_row[state] += weight * value
                        occupation_row[state] += coefficient * value
                if k != last_index:
                    next_current = [_ZERO] * self.size
                    for source, source_value in enumerate(current):
                        if source_value == _ZERO:
                            continue
                        for target, kernel_weight in sparse_kernel[source]:
                            next_current[target] += source_value * kernel_weight
                    current = next_current
            transition_rows.append(tuple(transition_row))
            occupation_rows.append(tuple(occupation_row))

        transition = tuple(transition_rows)
        occupation = tuple(occupation_rows)

        tail = last_tail_bound if last_tail_bound is not None else weights[-1]
        self.windows += 1
        self.series_terms += len(weights)
        return OperatorPair(
            transition=transition,
            occupation=occupation,
            duration=width,
            error_transition=tail + self.rounding_guard(),
            error_occupation=width * tail
            + self.rounding_guard(width),
        )

    def phase_pair(self, generator: Generator, duration: Decimal) -> OperatorPair:
        """Propagate one phase, subdividing only to keep Poisson means bounded."""
        if duration == _ZERO:
            return identity_pair(self.size)
        key = (id(generator), duration)
        cached = self._phase_cache.get(key)
        if cached is not None:
            return cached

        exits = [sum((dec(value) for _, value in row), _ZERO) for row in generator.rows]
        rate = max(exits, default=_ZERO)
        if rate == _ZERO:
            pair = OperatorPair(
                identity_matrix(self.size),
                tuple(
                    tuple(duration if i == j else _ZERO for j in range(self.size))
                    for i in range(self.size)
                ),
                duration,
                _ZERO,
                _ZERO,
            )
            self._phase_cache[key] = pair
            return pair

        mean = rate * duration
        count = max(
            1,
            int((mean / Decimal(12)).to_integral_value(rounding="ROUND_CEILING")),
        )
        width = duration / Decimal(count)
        while rate * width > Decimal(12):
            count += 1
            width = duration / Decimal(count)

        pair = self.window_pair(generator, rate, width)
        for _ in range(1, count):
            pair = self.compose(pair, self.window_pair(generator, rate, width))
        self._phase_cache[key] = pair
        return pair

    def partial_cycle_pair(self, start: Decimal, end: Decimal) -> OperatorPair:
        """Operator for ``[start, end]`` inside one canonical cycle."""
        if end <= start:
            return identity_pair(self.size)
        key = (start, end)
        cached = self._partial_cache.get(key)
        if cached is not None:
            return cached

        parts: list[OperatorPair] = []
        for index, phase in enumerate(self.schedule.phases):
            phase_start = self.phase_bounds[index]
            phase_end = self.phase_bounds[index + 1]
            overlap_start = max(start, phase_start)
            overlap_end = min(end, phase_end)
            if overlap_end > overlap_start:
                parts.append(
                    self.phase_pair(
                        phase.generator, overlap_end - overlap_start
                    )
                )
        if not parts:
            result = identity_pair(self.size)
        else:
            result = parts[0]
            for part in parts[1:]:
                result = self.compose(result, part)
        self._partial_cache[key] = result
        return result

    def cycle_pair(self) -> OperatorPair:
        if self._cycle is None:
            self._cycle = self.partial_cycle_pair(_ZERO, self.length)
        return self._cycle

    def physical_interval_pair(self, start_absolute: Decimal, end_absolute: Decimal) -> OperatorPair:
        """Operator for an absolute interval under the repeating phase map."""
        if end_absolute < start_absolute:
            raise ValueError("interval end precedes start")
        key = (start_absolute, end_absolute)
        cached = self._physical_cache.get(key)
        if cached is not None:
            return cached

        start_relative = start_absolute - self.origin
        end_relative = end_absolute - self.origin
        start_cycle = int(start_relative // self.length)
        start_phase = start_relative - start_cycle * self.length
        end_cycle = int(end_relative // self.length)
        end_phase = end_relative - end_cycle * self.length

        if start_cycle == end_cycle:
            result = self.partial_cycle_pair(start_phase, end_phase)
        else:
            parts = [self.partial_cycle_pair(start_phase, self.length)]
            middle_cycles = end_cycle - start_cycle - 1
            if middle_cycles > 0:
                parts.append(self.power_cycles(self.cycle_pair(), middle_cycles))
            parts.append(self.partial_cycle_pair(_ZERO, end_phase))
            result = parts[0]
            for part in parts[1:]:
                result = self.compose(result, part)

        self._physical_cache[key] = result
        return result

    def plan(self, segment: BatchSegment, queries: Sequence[PeriodicQuery]):
        plans: list[tuple[PeriodicQuery, OperatorPair]] = []
        for query in queries:
            moment = self.schedule.time_decimal(query.cycles, query.phase)
            if moment < self.start or moment > self.end:
                raise ValueError(
                    f"query {query.id!r} at physical time {as_float(moment)!r} "
                    f"is outside segment {segment.id!r} "
                    f"[{segment.start_time}, {segment.end_time}]"
                )
            pair = self.physical_interval_pair(self.start, moment)
            plans.append((query, pair))
        end_pair = self.physical_interval_pair(self.start, self.end)
        return tuple(plans), end_pair


# ---------------------------------------------------------------------------
# Batch endpoint and aggregator
# ---------------------------------------------------------------------------


class BatchWorker:
    """Prepare the queries owned by one batch and emit a segment report."""

    def __init__(
        self,
        segment: BatchSegment,
        queries: Sequence[PeriodicQuery] = (),
        *,
        precision: int | None = None,
    ) -> None:
        self.segment = segment
        self.queries = tuple(
            query for query in queries if query.segment_id == segment.id
        )
        self.precision = precision
        self.engine: PeriodicEngine | None = None
        self._plans: tuple[tuple[PeriodicQuery, OperatorPair], ...] | None = None
        self._end_pair: OperatorPair | None = None
        self.prepare_seconds = 0.0
        self.run_seconds = 0.0
        self.report: SegmentReport | None = None

    def prepare(self) -> "BatchWorker":
        started = time.perf_counter()
        self.engine = PeriodicEngine(
            self.segment.schedule,
            self.queries,
            self.segment.start_time,
            self.segment.end_time,
            precision=self.precision,
        )
        with localcontext() as context:
            context.prec = self.engine.precision
            self._plans, self._end_pair = self.engine.plan(
                self.segment, self.queries
            )
        self.prepare_seconds = time.perf_counter() - started
        return self

    @staticmethod
    def _convert_envelope(
        centers: Sequence[Decimal],
        radii: Sequence[Decimal],
        *,
        probability: bool,
    ) -> tuple[tuple[float, ...], tuple[tuple[float, float], ...], tuple[float, ...]]:
        center_floats: list[float] = []
        intervals: list[tuple[float, float]] = []
        reported_radii: list[float] = []
        for center_decimal, radius_decimal in zip(
            centers, radii, strict=True
        ):
            center_float = as_float(center_decimal)
            if not math.isfinite(center_float):
                center_float = math.copysign(math.inf, center_decimal)
                intervals.append((-math.inf, math.inf))
                reported_radii.append(math.inf)
                center_floats.append(center_float)
                continue

            lower_decimal = center_decimal - radius_decimal
            upper_decimal = center_decimal + radius_decimal
            if probability:
                lower_decimal = max(_ZERO, lower_decimal)
                upper_decimal = min(_ONE, upper_decimal)
            else:
                lower_decimal = max(_ZERO, lower_decimal)

            low = as_float(lower_decimal)
            high = as_float(upper_decimal)
            # One outward ULP makes the published float interval robust to the
            # final Decimal-to-float conversion.
            if math.isfinite(low):
                low = math.nextafter(low, -math.inf)
            if math.isfinite(high):
                high = math.nextafter(high, math.inf)
            low = max(0.0, low)
            if probability:
                high = min(1.0, high)

            # The reported scalar radius also includes float rounding around
            # the central reading; this is the bound callers compare with eps.
            radius_float = as_float(radius_decimal) + math.ulp(center_float)
            center_floats.append(center_float)
            intervals.append((low, high))
            reported_radii.append(radius_float)
        return (
            tuple(center_floats),
            tuple(intervals),
            tuple(reported_radii),
        )

    def _answer_for_query(
        self,
        query: PeriodicQuery,
        pair: OperatorPair,
        mass: tuple[Decimal, ...],
        mass_error: tuple[Decimal, ...],
        prior_occupation: tuple[Decimal, ...],
        prior_occupation_error: tuple[Decimal, ...],
    ) -> QueryAnswer:
        assert self.engine is not None
        size = self.engine.size
        mass_total = sum(mass, _ZERO)
        probability_center = multiply_vector(mass, pair.transition)
        local_occupation = multiply_vector(mass, pair.occupation)

        # Propagate the incoming per-state uncertainty through the stored
        # nonnegative operators; add a norm guard for operator approximation.
        input_probability_error = multiply_vector(mass_error, pair.transition)
        input_occupation_error = multiply_vector(mass_error, pair.occupation)
        error_mass_total = sum(mass_error, _ZERO)

        probability_radius = tuple(
            mass_total * pair.error_transition
            + input_probability_error[j]
            + error_mass_total * pair.error_transition
            for j in range(size)
        )
        local_occupation_radius = tuple(
            mass_total * pair.error_occupation
            + input_occupation_error[j]
            + error_mass_total * pair.error_occupation
            for j in range(size)
        )
        global_occupation = tuple(
            prior_occupation[j] + local_occupation[j] for j in range(size)
        )
        global_occupation_radius = tuple(
            prior_occupation_error[j] + local_occupation_radius[j]
            for j in range(size)
        )

        probability, probability_interval, probability_error = (
            self._convert_envelope(
                probability_center, probability_radius, probability=True
            )
        )
        occupancy, occupancy_interval, occupancy_error = self._convert_envelope(
            global_occupation, global_occupation_radius, probability=False
        )

        probability_tolerance = float(query.probability_tolerance)
        occupancy_tolerance = float(query.occupancy_tolerance)
        # Compare the published float radius, including float rounding guard.
        probability_valid = all(
            error <= probability_tolerance
            for error in probability_error
        )
        occupancy_valid = all(
            error <= occupancy_tolerance
            for error in occupancy_error
        )

        return QueryAnswer(
            query_id=query.id,
            segment_id=self.segment.id,
            schedule_id=self.segment.schedule.schedule_id,
            states=self.segment.schedule.states,
            physical_time=self.segment.schedule.time_float(
                query.cycles, query.phase
            ),
            cycles=query.cycles,
            phase=query.phase,
            probability=probability,
            probability_interval=probability_interval,
            probability_error=probability_error,
            occupancy=occupancy,
            occupancy_interval=occupancy_interval,
            occupancy_error=occupancy_error,
            probability_tolerance=probability_tolerance,
            occupancy_tolerance=occupancy_tolerance,
            probability_valid=probability_valid,
            occupancy_valid=occupancy_valid,
        )

    def run(self, handoff: Handoff | None = None) -> SegmentReport:
        if self.engine is None or self._plans is None or self._end_pair is None:
            self.prepare()
        assert self.engine is not None
        assert self._plans is not None
        assert self._end_pair is not None

        started = time.perf_counter()
        states = self.segment.schedule.states
        size = len(states)
        if handoff is None:
            handoff = Handoff.initial(states, {states[0]: 1.0})
        if len(handoff.probability) != size:
            raise ValueError("handoff state axis does not match segment")

        with localcontext() as context:
            context.prec = self.engine.precision
            mass = tuple(dec(value) for value in handoff.probability)
            mass_error = tuple(dec(value) for value in handoff.probability_error)
            prior_occupation = tuple(dec(value) for value in handoff.occupation)
            prior_occupation_error = tuple(
                dec(value) for value in handoff.occupation_error
            )

            answers = tuple(
                self._answer_for_query(
                    query,
                    pair,
                    mass,
                    mass_error,
                    prior_occupation,
                    prior_occupation_error,
                )
                for query, pair in self._plans
            )

            # Segment-end summary is the actual handoff to the next batch.
            end_probability_center = multiply_vector(
                mass, self._end_pair.transition
            )
            end_segment_occupation = multiply_vector(
                mass, self._end_pair.occupation
            )
            end_input_probability_error = multiply_vector(
                mass_error, self._end_pair.transition
            )
            end_input_occupation_error = multiply_vector(
                mass_error, self._end_pair.occupation
            )
            mass_total = sum(mass, _ZERO)
            error_mass_total = sum(mass_error, _ZERO)
            end_probability_radius = tuple(
                mass_total * self._end_pair.error_transition
                + end_input_probability_error[j]
                + error_mass_total * self._end_pair.error_transition
                for j in range(size)
            )
            end_occupation_radius = tuple(
                mass_total * self._end_pair.error_occupation
                + end_input_occupation_error[j]
                + error_mass_total * self._end_pair.error_occupation
                for j in range(size)
            )
            cumulative_end_occupation = tuple(
                prior_occupation[j] + end_segment_occupation[j]
                for j in range(size)
            )
            cumulative_end_occupation_radius = tuple(
                prior_occupation_error[j] + end_occupation_radius[j]
                for j in range(size)
            )

            (
                terminal_probability,
                terminal_interval,
                terminal_error,
            ) = self._convert_envelope(
                end_probability_center,
                end_probability_radius,
                probability=True,
            )
            (
                segment_occupation,
                segment_occupation_interval,
                segment_occupation_error,
            ) = self._convert_envelope(
                end_segment_occupation,
                end_occupation_radius,
                probability=False,
            )
            (
                cumulative_occupation,
                _cumulative_interval,
                cumulative_error,
            ) = self._convert_envelope(
                cumulative_end_occupation,
                cumulative_end_occupation_radius,
                probability=False,
            )

        max_cycles = max((query.cycles for query in self.queries), default=0)
        stats = BatchStats(
            state_count=size,
            phase_windows=self.engine.windows,
            series_terms=self.engine.series_terms,
            matrix_compositions=self.engine.matrix_compositions,
            max_query_cycles=max_cycles,
            precision=self.engine.precision,
            prepare_seconds=self.prepare_seconds,
            run_seconds=time.perf_counter() - started,
        )
        # Boundary summaries carry the same conservative envelopes into the
        # next handoff; their finite/ordered nature is the only local gate.
        terminal_valid = all(math.isfinite(value) for value in terminal_error)
        occupation_valid = all(
            math.isfinite(value) for value in segment_occupation_error
        )
        next_handoff = Handoff(
            probability=terminal_probability,
            probability_error=terminal_error,
            occupation=cumulative_occupation,
            occupation_error=cumulative_error,
            segment_id=self.segment.id,
        )
        self.run_seconds = stats.run_seconds
        self.report = SegmentReport(
            segment_id=self.segment.id,
            schedule_id=self.segment.schedule.schedule_id,
            position=self.segment.position,
            states=states,
            query_answers=answers,
            terminal_probability=terminal_probability,
            terminal_probability_interval=terminal_interval,
            terminal_probability_error=terminal_error,
            terminal_probability_valid=terminal_valid,
            segment_occupation=segment_occupation,
            segment_occupation_interval=segment_occupation_interval,
            segment_occupation_error=segment_occupation_error,
            segment_occupation_valid=occupation_valid,
            next_handoff=next_handoff,
            stats=stats,
        )
        return self.report


class ReplyAggregator:
    """Collect batch reports/query packets regardless of arrival order."""

    def __init__(self, schedule_id: str | None = None) -> None:
        self.schedule_id = schedule_id
        self._reports: dict[str, SegmentReport] = {}
        self._answers: dict[str, QueryAnswer] = {}
        self._answer_history: dict[str, list[QueryAnswer]] = {}
        self._point_history: dict[tuple[str, float], list[QueryAnswer]] = {}

    def add_report(self, report: SegmentReport) -> SegmentReport:
        if self.schedule_id is not None and report.schedule_id != self.schedule_id:
            raise ValueError("report belongs to a different schedule_id")
        self._reports[report.segment_id] = report
        for answer in report.query_answers:
            self.add_answer(answer)
        return report

    def add_answer(self, answer: QueryAnswer) -> QueryAnswer:
        if self.schedule_id is not None and answer.schedule_id != self.schedule_id:
            raise ValueError("answer belongs to a different schedule_id")
        self._answers[answer.query_id] = answer
        self._answer_history.setdefault(answer.query_id, []).append(answer)
        point_key = (answer.schedule_id, answer.physical_time)
        self._point_history.setdefault(point_key, []).append(answer)
        return answer

    def add_reports(
        self,
        reports: Sequence[SegmentReport],
        *,
        shuffle: bool = False,
        seed: int | None = None,
    ) -> tuple[SegmentReport, ...]:
        ordered = list(reports)
        if shuffle:
            random.Random(seed).shuffle(ordered)
        for report in ordered:
            self.add_report(report)
        return tuple(ordered)

    def report(self, segment_id: str) -> SegmentReport:
        return self._reports[segment_id]

    def get(self, query_id: str) -> QueryAnswer:
        return self._answers[query_id]

    def answers(self, query_ids: Sequence[str]) -> tuple[QueryAnswer, ...]:
        return tuple(self._answers[query_id] for query_id in query_ids)

    def answer_history(self, query_id: str) -> tuple[QueryAnswer, ...]:
        return tuple(self._answer_history.get(query_id, ()))

    def point_answers(
        self, schedule_id: str, physical_time: float
    ) -> tuple[QueryAnswer, ...]:
        return tuple(self._point_history.get((schedule_id, float(physical_time)), ()))

    def merge_point(
        self, schedule_id: str, physical_time: float
    ) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
        """Intersect all packets received for one schedule/physical time."""
        answers = self.point_answers(schedule_id, physical_time)
        if not answers:
            raise KeyError((schedule_id, physical_time))
        return intersect_query_answers(answers)

    def reports(self) -> tuple[SegmentReport, ...]:
        return tuple(self._reports.values())


def intersect_query_answers(
    answers: Sequence[QueryAnswer],
) -> tuple[tuple[tuple[float, float], ...], tuple[tuple[float, float], ...]]:
    """Intersect rigorous envelopes for one physical point from replays/cuts.

    Every input envelope is required to contain the same true physical value.
    Intersection therefore remains an enclosure and usually tightens it.
    """
    if not answers:
        raise ValueError("at least one answer is required")
    size = len(answers[0].states)
    if any(len(answer.states) != size for answer in answers[1:]):
        raise ValueError("answers must use the same state axis")
    probability_interval = tuple(
        (
            max(answer.probability_interval[state][0] for answer in answers),
            min(answer.probability_interval[state][1] for answer in answers),
        )
        for state in range(size)
    )
    occupancy_interval = tuple(
        (
            max(answer.occupancy_interval[state][0] for answer in answers),
            min(answer.occupancy_interval[state][1] for answer in answers),
        )
        for state in range(size)
    )
    return probability_interval, occupancy_interval


# ---------------------------------------------------------------------------
# End-to-end partition execution and query routing
# ---------------------------------------------------------------------------


def route_periodic_queries(
    segments: Sequence[BatchSegment],
    points: Sequence[tuple[Any, int, float] | PeriodicQuery],
    *,
    probability_tolerance: float = 1e-8,
    occupancy_tolerance: float = 1e-6,
) -> tuple[PeriodicQuery, ...]:
    """Route canonical physical points to the segment containing each time.

    A point may be supplied as ``(query_id, completed_cycles, phase_time)`` or
    as an already constructed :class:`PeriodicQuery` whose ``segment_id`` is
    ignored/rewritten by physical containment.
    """
    ordered = sorted(segments, key=lambda segment: segment.start_time)
    routed: list[PeriodicQuery] = []
    for point in points:
        if isinstance(point, PeriodicQuery):
            query_id = point.id
            cycles = point.cycles
            phase = point.phase
            p_tol = point.probability_tolerance
            o_tol = point.occupancy_tolerance
        else:
            query_id, cycles, phase = point
            p_tol = probability_tolerance
            o_tol = occupancy_tolerance
        schedule = ordered[0].schedule
        moment = schedule.time_decimal(cycles, phase)
        matches = [
            segment
            for segment in ordered
            if dec(segment.start_time) <= moment <= dec(segment.end_time)
            and segment.schedule.schedule_id == schedule.schedule_id
        ]
        if not matches:
            raise ValueError(
                f"point {query_id} at physical time {as_float(moment)} has no segment"
            )
        # At a shared boundary the earlier segment owns the left-closed point.
        segment = matches[0]
        routed.append(
            PeriodicQuery(
                query_id,
                segment.id,
                cycles=cycles,
                phase=phase,
                probability_tolerance=p_tol,
                occupancy_tolerance=o_tol,
            )
        )
    return tuple(routed)


@dataclass(frozen=True, slots=True)
class PartitionResult:
    segments: tuple[BatchSegment, ...]
    reports: tuple[SegmentReport, ...]
    answers: tuple[QueryAnswer, ...]
    aggregator: ReplyAggregator
    final_handoff: Handoff


def run_partition(
    segments: Sequence[BatchSegment],
    queries: Sequence[PeriodicQuery],
    initial: str | Mapping[str, float] | Sequence[float],
    *,
    precision: int | None = None,
    shuffle_reports: bool = False,
    seed: int | None = None,
    aggregator: ReplyAggregator | None = None,
) -> PartitionResult:
    """Run all batch endpoints in physical order and collect their packets.

    Batch schedules are never merged into one central schedule: each worker
    receives only its own segment and the queries routed to it.  Probability
    and cumulative occupation are carried through the handoff chain.
    """
    ordered = tuple(sorted(segments, key=lambda segment: segment.start_time))
    if not ordered:
        raise ValueError("at least one segment is required")
    segment_ids = [segment.id for segment in ordered]
    if len(set(segment_ids)) != len(segment_ids):
        raise ValueError("segment ids must be unique")
    states = ordered[0].schedule.states
    for previous, current in zip(ordered, ordered[1:]):
        if current.schedule.states != states:
            raise ValueError("all segments must share one state axis")
        boundary_tolerance = Decimal("1e-12") * max(
            _ONE, abs(dec(previous.end_time)), abs(dec(current.start_time))
        )
        overlap = dec(previous.end_time) - dec(current.start_time)
        if overlap > boundary_tolerance:
            raise ValueError("segments must form a non-overlapping partition")
        gap = dec(current.start_time) - dec(previous.end_time)
        if gap > boundary_tolerance:
            raise ValueError("batch segments must be contiguous")

    query_ids = [query.id for query in queries]
    if len(set(query_ids)) != len(query_ids):
        raise ValueError("query ids must be unique within a partition")
    unknown = {
        query.segment_id
        for query in queries
        if query.segment_id not in set(segment_ids)
    }
    if unknown:
        raise ValueError(f"queries reference unknown segments: {sorted(unknown)}")

    handoff = Handoff.initial(states, initial)
    reports: list[SegmentReport] = []
    for segment in ordered:
        segment_queries = tuple(
            query for query in queries if query.segment_id == segment.id
        )
        worker = BatchWorker(
            segment, segment_queries, precision=precision
        ).prepare()
        report = worker.run(handoff)
        reports.append(report)
        handoff = report.next_handoff

    collector = aggregator or ReplyAggregator()
    collector.add_reports(reports, shuffle=shuffle_reports, seed=seed)
    answers = collector.answers(query_ids)
    return PartitionResult(
        segments=ordered,
        reports=tuple(reports),
        answers=answers,
        aggregator=collector,
        final_handoff=handoff,
    )


# Convenience aliases for callers preferring the task vocabulary.
PeriodicBatch = PeriodicSchedule
BatchSchedule = PeriodicSchedule
Batch = BatchSegment
Segment = BatchSegment
Query = PeriodicQuery
BatchQuery = PeriodicQuery
QueryResponse = QueryAnswer
BatchReport = SegmentReport
Aggregate = ReplyAggregator
BatchAggregator = ReplyAggregator
BatchEndpoint = BatchWorker
BatchPlanner = BatchWorker
solve_periodic_batches = run_partition
