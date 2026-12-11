"""Local trajectory fragments, boundary evidence and per-scheme local scores.

Each fragment worker keeps its own raw dwell intervals and exact jump records.
A worker never hands the raw records to the aggregator; it publishes a
:class:`FragmentMessage` carrying only structural evidence, candidate state
ranges and, for every local state-code assignment, the local log-likelihood
under each rate scheme together with its support status.

Time axis convention
--------------------
The full trajectory occupies the half-open interval ``[t0, horizon)``.  A
fragment covers the half-open coverage interval ``[start, end)``.  An event at
exactly ``end`` is the fragment's right-boundary event; the dwell interval that
precedes it is still owned by this fragment.  Boundary jumps therefore use the
rate of the phase in force at the jump instant, matching the library convention
that boundary jumps belong to the new phase while the preceding holding time
stays with the leaving fragment.
"""
from bisect import bisect_right
from dataclasses import dataclass
from itertools import accumulate, product
from math import fsum, inf, isfinite, log
from types import MappingProxyType

from .schedule import validate_schedule


@dataclass(frozen=True, slots=True)
class Jump:
    """One exact physical jump kept by a fragment worker.

    ``identity`` is a globally unique event identity used to merge boundary
    reports; ``source`` and ``target`` are state codes (not resolved states).
    """

    identity: object
    time: float
    source: str
    target: str

    def __post_init__(self):
        if not self.identity and not isinstance(self.identity, int):
            raise ValueError('missing jump identity')
        if not isfinite(self.time) or self.time < 0:
            raise ValueError('invalid jump time')
        if not self.source or not self.target or self.source == self.target:
            raise ValueError('a physical jump must change state codes')


@dataclass(frozen=True, slots=True)
class BoundaryEvent:
    """A jump reported on a fragment boundary for reconciliation with a neighbour."""

    identity: object
    time: float
    source: str
    target: str

    def __post_init__(self):
        if not self.identity and not isinstance(self.identity, int):
            raise ValueError('missing boundary event identity')
        if not isfinite(self.time) or self.time < 0:
            raise ValueError('invalid boundary event time')
        if not self.source or not self.target or self.source == self.target:
            raise ValueError('a boundary event must change state codes')


@dataclass(frozen=True, slots=True)
class Fragment:
    """Raw evidence retained by one worker: dwell intervals and exact jumps.

    ``dwell`` maps a state code to the half-open ``[lo, hi)`` intervals during
    which the chain sat in that code inside this fragment.  The dwell intervals
    must partition the fragment coverage ``[start, end)`` without overlap.
    ``events`` are the jumps owned by the fragment, i.e. times in
    ``(start, end]``; the right-boundary event at ``end`` is the last one.
    ``left_boundary`` optionally mirrors the event at ``start`` reported by the
    preceding fragment; it is evidence only and is never scored here.
    """

    segment_id: object
    start: float
    end: float
    initial_code: str
    events: tuple[Jump, ...] = ()
    candidates: tuple[tuple[str, tuple[str, ...]], ...] = ()
    dwell: tuple[tuple[str, tuple[tuple[float, float], ...]], ...] = ()
    left_boundary: object = None

    def __post_init__(self):
        if not self.segment_id and not isinstance(self.segment_id, int):
            raise ValueError('missing segment identity')
        if not isfinite(self.start) or not isfinite(self.end) or not self.start < self.end:
            raise ValueError('fragment must span a positive interval')
        if not self.initial_code:
            raise ValueError('missing initial state code')
        events = tuple(self.events)
        previous = self.start
        state = self.initial_code
        for event in events:
            if not self.start < event.time <= self.end:
                raise ValueError('fragment event outside its coverage')
            if event.time <= previous:
                raise ValueError('fragment events must be strictly increasing')
            if event.source != state:
                raise ValueError('jump source does not follow the fragment state code')
            previous, state = event.time, event.target
        identities = [event.identity for event in events]
        if len(set(identities)) != len(identities):
            raise ValueError('duplicate jump identity inside a fragment')
        candidate_map = {}
        for code, states in self.candidates:
            if not code:
                raise ValueError('missing candidate state code')
            states = tuple(states)
            if not states or len(set(states)) != len(states):
                raise ValueError('each state code needs a non-empty set of distinct candidates')
            if code in candidate_map:
                raise ValueError('duplicate candidate range for a state code')
            candidate_map[code] = states
        object.__setattr__(self, 'candidates',
                           tuple((code, candidate_map[code]) for code in sorted(candidate_map)))
        codes = {self.initial_code}
        codes.update(event.source for event in events)
        codes.update(event.target for event in events)
        codes.update(self.dwell_code_iter())
        if self.left_boundary is not None:
            codes.add(self.left_boundary.source)
            codes.add(self.left_boundary.target)
        missing = codes - set(candidate_map)
        if missing:
            raise ValueError('every used state code needs a candidate range')
        self._validate_dwell()
        if self.left_boundary is not None:
            if not isinstance(self.left_boundary, BoundaryEvent):
                raise ValueError('left boundary evidence must be a BoundaryEvent')
            if self.left_boundary.time != self.start:
                raise ValueError('left boundary event must sit on the fragment start')
        object.__setattr__(self, 'events', events)
        object.__setattr__(self, 'dwell', tuple(sorted(self.dwell)))

    def dwell_code_iter(self):
        for code, intervals in self.dwell:
            for _ in intervals:
                yield code

    def _validate_dwell(self):
        pieces = []
        for code, intervals in self.dwell:
            if not code:
                raise ValueError('dwell interval missing a state code')
            for lo, hi in intervals:
                if not isfinite(lo) or not isfinite(hi) or not lo < hi:
                    raise ValueError('dwell interval must have positive length')
                if lo < self.start or hi > self.end:
                    raise ValueError('dwell interval outside the fragment coverage')
                pieces.append((lo, hi, code))
        if not pieces:
            raise ValueError('a fragment must record dwell covering its interval')
        pieces.sort()
        cursor = self.start
        for lo, hi, _ in pieces:
            if lo != cursor:
                raise ValueError('dwell intervals must partition the fragment without gaps or overlap')
            cursor = hi
        if cursor != self.end:
            raise ValueError('dwell intervals must cover the whole fragment')

    @property
    def candidate_map(self):
        return MappingProxyType({code: states for code, states in self.candidates})

    @property
    def codes(self):
        """Every state code referenced by the fragment in sorted order."""
        seen = {self.initial_code}
        for event in self.events:
            seen.add(event.source)
            seen.add(event.target)
        for code, _ in self.dwell:
            seen.add(code)
        if self.left_boundary is not None:
            seen.add(self.left_boundary.source)
            seen.add(self.left_boundary.target)
        return tuple(sorted(seen))

    @property
    def right_boundary(self):
        """The terminal event at ``end``, if the fragment ends on a jump."""
        if self.events and self.events[-1].time == self.end:
            event = self.events[-1]
            return BoundaryEvent(event.identity, event.time, event.source, event.target)
        return None

    def dwell_intervals(self):
        for code, intervals in self.dwell:
            for lo, hi in intervals:
                yield lo, hi, code


@dataclass(frozen=True, slots=True)
class LocalScore:
    """Local evidence for one assignment of the fragment's state codes.

    ``assignment`` aligns with :attr:`FragmentMessage.codes`.  ``scores`` maps a
    scheme label to the local log-likelihood (``-inf`` when the scheme does not
    support the assignment).  ``supported`` maps a scheme label to whether the
    assignment is locally legal under every rate edge and holding rate of that
    scheme.  ``valid`` is the scheme-independent structural legality: the
    assignment resolves every code and every owned jump changes state.
    """

    assignment: tuple[str, ...]
    scores: dict
    supported: dict
    valid: bool


@dataclass(frozen=True, slots=True)
class FragmentMessage:
    """Everything a worker publishes; raw dwell lengths never leave the worker."""

    segment_id: object
    start: float
    end: float
    initial_code: str
    codes: tuple[str, ...]
    candidates: tuple[tuple[str, tuple[str, ...]], ...]
    owned_events: tuple[Jump, ...]
    right_boundary: object
    left_boundary: object
    dwell_covers_fragment: bool
    scores: tuple[LocalScore, ...]

    @property
    def candidate_map(self):
        return MappingProxyType({code: states for code, states in self.candidates})

    def local_view(self, assignment):
        """Return the worker's :class:`LocalScore` for a global code assignment."""
        wanted = tuple(assignment[code] for code in self.codes)
        for row in self.scores:
            if row.assignment == wanted:
                return row
        raise KeyError('assignment is not a local candidate interpretation')


def _holding_terms(phases, boundaries, start, end, state_index):
    terms = []
    for phase, boundary in zip(phases, boundaries):
        overlap = max(0.0, min(end, boundary) - max(start, boundary - phase.duration))
        if overlap:
            terms.append(-overlap * phase.generator.exits[state_index])
    return terms


def score_fragment(fragment, schemes, horizon):
    """Score one fragment locally under every rate scheme.

    ``schemes`` maps a scheme label to a tuple of :class:`~jumpbasin.Phase`
    objects (a piecewise constant generator schedule).  All schemes must share
    one state axis and cover ``[0, horizon]``.  The returned
    :class:`FragmentMessage` contains local scores and support flags but no raw
    dwell lengths.
    """
    if not isinstance(fragment, Fragment):
        raise ValueError('score_fragment expects a Fragment')
    if not schemes:
        raise ValueError('at least one rate scheme is required')
    labels = tuple(sorted(schemes))
    prepared = {}
    axes = set()
    for label in labels:
        phases = validate_schedule(schemes[label])
        boundaries = tuple(accumulate(phase.duration for phase in phases))
        if not isfinite(horizon) or horizon <= 0 or abs(boundaries[-1] - horizon) > 1e-12 * horizon:
            raise ValueError('every scheme must cover the declared horizon')
        axes.add(phases[0].generator.states)
        prepared[label] = (phases, boundaries)
    if len(axes) != 1:
        raise ValueError('schemes must share one state axis')
    states = next(iter(axes))
    state_index = {state: i for i, state in enumerate(states)}

    candidate_map = fragment.candidate_map
    codes = fragment.codes
    options = [candidate_map[code] for code in codes]

    rows = []
    for picked in product(*options):
        assignment = dict(zip(codes, picked))
        valid = True
        for event in fragment.events:
            if assignment[event.source] == assignment[event.target]:
                valid = False
        if fragment.left_boundary is not None:
            event = fragment.left_boundary
            if assignment[event.source] == assignment[event.target]:
                valid = False
        off_axis = any(state not in state_index for state in picked)
        scores = {}
        supported = {}
        for label in labels:
            if not valid or off_axis:
                scores[label] = -inf
                supported[label] = False
                continue
            score, ok = _local_log_likelihood(fragment, assignment, prepared[label], state_index)
            scores[label] = score
            supported[label] = ok
        rows.append(LocalScore(tuple(picked), scores, supported, valid))

    return FragmentMessage(
        segment_id=fragment.segment_id,
        start=fragment.start,
        end=fragment.end,
        initial_code=fragment.initial_code,
        codes=codes,
        candidates=fragment.candidates,
        owned_events=fragment.events,
        right_boundary=fragment.right_boundary,
        left_boundary=fragment.left_boundary,
        dwell_covers_fragment=True,
        scores=tuple(rows),
    )


def _local_log_likelihood(fragment, assignment, prepared, state_index):
    phases, boundaries = prepared
    terms = []
    for lo, hi, code in fragment.dwell_intervals():
        index = state_index[assignment[code]]
        terms.extend(_holding_terms(phases, boundaries, lo, hi, index))
    for event in fragment.events:
        source = assignment[event.source]
        target = assignment[event.target]
        if source == target:
            return -inf, False
        phase_index = min(len(phases) - 1, bisect_right(boundaries, event.time))
        model = phases[phase_index].generator
        rate = dict(model.rows[state_index[source]]).get(state_index[target], 0)
        if not rate:
            return -inf, False
        terms.append(log(rate))
    return fsum(terms), True


def reconstruct_path(fragment):
    """Reconstruct the local state-code path (for reviewer cross-checks)."""
    return fragment.initial_code, tuple((event.time, event.target) for event in fragment.events)
