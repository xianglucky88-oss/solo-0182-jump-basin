"""Joint review of fragment score messages without reading raw fragments.

The aggregator never sees dwell lengths or rate edges.  It receives only
:class:`~jumpbasin.fragments.FragmentMessage` objects published by the fragment
workers and reconstructs whole-trajectory answers from:

* structural coverage and boundary evidence,
* per-code candidate state ranges,
* local log-likelihood and support tables for the two rate schemes.

Whole-trajectory log-likelihoods are sums of fragment-local scores because the
half-open fragment coverages partition the time axis and boundary events are
owned by exactly one fragment.  Consequently the review result is invariant to
segmentation and to the order in which the worker messages arrive.
"""
from dataclasses import dataclass, field
from itertools import product
from math import fsum, inf

# Structural / protocol failure kinds, each separately identifiable.
MISSING_SEGMENTS = 'missing_segments'
DWELL_OVERLAP = 'dwell_overlap'
BOUNDARY_CONFLICT = 'boundary_conflict'
NO_INTERPRETATION = 'no_legal_interpretation'
PARTIAL_SCHEME_SUPPORT = 'partial_scheme_support'
EMPTY_COMMON_SUPPORT = 'empty_common_support'
OK = 'ok'


@dataclass(frozen=True, slots=True)
class ExtremumView:
    """The full interpretation attaining one bound and its per-fragment evidence."""

    assignment: dict
    difference: float
    totals: dict
    fragments: tuple

    def local_score(self, segment_id):
        for fragment in self.fragments:
            if fragment[0] == segment_id:
                return fragment[1]
        raise KeyError('unknown segment')


@dataclass(frozen=True, slots=True)
class JointReview:
    """Whole-trajectory joint scoring result.

    ``status`` is one of the module-level status constants.  ``reasons`` lists
    every structural problem detected so that missing segments, overlaps and
    boundary conflicts remain separately identifiable.  When a legal common
    interpretation exists, ``lower`` and ``upper`` bound the signed
    log-likelihood difference of the first scheme relative to the second.
    """

    status: str
    reasons: tuple[str, ...] = ()
    scheme_labels: tuple[str, ...] = ()
    segment_ids: tuple = ()
    missing_segments: tuple = ()
    conflicts: tuple[str, ...] = ()
    candidate_ranges: dict = field(default_factory=dict)
    interpretations: int = 0
    supported_counts: dict = field(default_factory=dict)
    lower: float = inf
    upper: float = -inf
    lower_view: object = None
    upper_view: object = None

    @property
    def has_bounds(self):
        return self.lower_view is not None and self.upper_view is not None

    @property
    def partial_support(self):
        """Scheme labels that support only some legal interpretations."""
        if self.status != PARTIAL_SCHEME_SUPPORT:
            return ()
        return tuple(label for label, count in self.supported_counts.items()
                     if 0 < count < self.interpretations)

    def difference_sign(self):
        """Sign of a resolvable non-zero difference; ``0`` when indistinguishable."""
        if not self.has_bounds:
            raise ValueError('no common support, so no sign is defined')
        if self.lower > 0:
            return 1
        if self.upper < 0:
            return -1
        return 0


def _within_tolerance(value, reference):
    """Bound comparison with the 1e-9 absolute / 1e-9 relative reference rule."""
    return abs(value - reference) <= max(1e-9, 1e-9 * abs(reference))


def joint_review(messages, start, horizon, expected_segments=None):
    """Combine fragment messages into a whole-trajectory joint review.

    ``messages`` may arrive in any order and may use any segmentation of the
    same trajectory; only the published score and support information is read.
    ``expected_segments`` optionally names every fragment that should report,
    enabling missing identities to be reported even before coverage is checked.
    """
    messages = tuple(messages)
    if not messages:
        return JointReview(MISSING_SEGMENTS, (MISSING_SEGMENTS,),
                           missing_segments=tuple(expected_segments or ()))
    labels = _scheme_labels(messages)
    reasons = []
    conflicts = []

    missing = _missing_identities(messages, expected_segments)
    if missing:
        reasons.append(MISSING_SEGMENTS)

    ordered = sorted(messages, key=lambda message: (message.start, message.end, repr(message.segment_id)))
    segment_ids = tuple(message.segment_id for message in ordered)
    coverage_gaps, overlap = _coverage(ordered, start, horizon)
    if coverage_gaps:
        reasons.append(MISSING_SEGMENTS)
        conflicts.extend(coverage_gaps)
    if overlap:
        reasons.append(DWELL_OVERLAP)
        conflicts.extend(overlap)

    boundary_conflicts = _boundary_conflicts(ordered)
    if boundary_conflicts:
        reasons.append(BOUNDARY_CONFLICT)
        conflicts.extend(boundary_conflicts)

    duplicate_events = _duplicate_event_identities(ordered)
    if duplicate_events:
        reasons.append(BOUNDARY_CONFLICT)
        conflicts.extend(duplicate_events)

    candidate_ranges = _candidate_ranges(ordered)
    empty_codes = tuple(sorted(code for code, states in candidate_ranges.items() if not states))
    if empty_codes:
        reasons.append(NO_INTERPRETATION)
        conflicts.extend(f'empty candidate intersection: {code}' for code in empty_codes)

    if reasons:
        return JointReview(_primary_status(reasons), tuple(dict.fromkeys(reasons)), labels,
                           segment_ids, tuple(missing), tuple(conflicts), candidate_ranges)

    legal = _legal_interpretations(ordered, candidate_ranges)
    if not legal:
        return JointReview(NO_INTERPRETATION, (NO_INTERPRETATION,), labels, segment_ids,
                           (), (), candidate_ranges, 0, {label: 0 for label in labels})

    supported_counts, records = _score_interpretations(ordered, legal, labels)
    common = [record for record in records if record['common']]
    if not common:
        # Empty common support is its own identifiable outcome, whether or not
        # each scheme individually supports a strict subset of interpretations.
        status = EMPTY_COMMON_SUPPORT
        return JointReview(status, (status,), labels, segment_ids, (), (), candidate_ranges,
                           len(legal), supported_counts)

    lower_record = _extremum(common, 'difference', choose=min)
    upper_record = _extremum(common, 'difference', choose=max)
    status = OK
    if any(0 < supported_counts[label] < len(legal) for label in labels):
        status = PARTIAL_SCHEME_SUPPORT
    return JointReview(
        status, (), labels, segment_ids, (), (), candidate_ranges, len(legal),
        supported_counts, lower_record['difference'], upper_record['difference'],
        _view(lower_record, labels), _view(upper_record, labels),
    )


def _scheme_labels(messages):
    label_sets = []
    for message in messages:
        if not message.scores:
            raise ValueError('fragment message carries no local scores')
        label_sets.append(tuple(sorted(message.scores[0].scores)))
    labels = label_sets[0]
    if len(labels) != 2 or any(set(group) != set(labels) for group in label_sets):
        raise ValueError('joint review needs exactly two consistently labelled schemes')
    return labels


def _missing_identities(messages, expected_segments):
    if expected_segments is None:
        return ()
    seen = {message.segment_id for message in messages}
    return tuple(segment_id for segment_id in expected_segments if segment_id not in seen)


def _coverage(ordered, start, horizon):
    gaps = []
    overlaps = []
    cursor = start
    previous_id = None
    for message in ordered:
        if message.start < cursor:
            overlaps.append(
                f'segment {message.segment_id} overlaps {previous_id} on the time axis')
        elif message.start > cursor:
            gaps.append(f'uncovered interval [{cursor}, {message.start})')
        if not message.dwell_covers_fragment:
            overlaps.append(f'segment {message.segment_id} dwell does not cover its interval')
        cursor = max(cursor, message.end)
        previous_id = message.segment_id
    if cursor < horizon:
        gaps.append(f'uncovered interval [{cursor}, {horizon})')
    elif cursor > horizon:
        overlaps.append('fragment coverage extends beyond the declared horizon')
    return gaps, overlaps


def _boundary_conflicts(ordered):
    conflicts = []
    for left, right in zip(ordered, ordered[1:]):
        if left.end != right.start:
            continue
        left_event = left.right_boundary
        right_event = right.left_boundary
        if left_event is None and right_event is None:
            continue
        if left_event is None or right_event is None:
            conflicts.append(
                f'boundary {left.end}: only one neighbour reports an event')
            continue
        if left_event.identity != right_event.identity:
            conflicts.append(
                f'boundary {left.end}: event identities {left_event.identity} '
                f'and {right_event.identity} disagree')
            continue
        if (left_event.time != right_event.time or left_event.source != right_event.source
                or left_event.target != right_event.target):
            conflicts.append(
                f'boundary {left.end}: shared event {left_event.identity} has conflicting content')
    return conflicts


def _duplicate_event_identities(ordered):
    seen = {}
    conflicts = []
    for message in ordered:
        for event in message.owned_events:
            if event.identity in seen:
                conflicts.append(
                    f'event identity {event.identity} reported by both '
                    f'{seen[event.identity]} and {message.segment_id}')
            else:
                seen[event.identity] = message.segment_id
    return conflicts


def _candidate_ranges(ordered):
    """Intersect the candidate states of every fragment that uses a code."""
    intersections = {}
    for message in ordered:
        for code, states in message.candidates:
            states = frozenset(states)
            intersections[code] = states if code not in intersections else intersections[code] & states
    return {code: tuple(sorted(states)) for code, states in intersections.items()}


def _legal_interpretations(ordered, candidate_ranges):
    codes = tuple(sorted(candidate_ranges))
    options = [candidate_ranges[code] for code in codes]
    legal = []
    for picked in product(*options):
        assignment = dict(zip(codes, picked))
        if all(_locally_valid(message, assignment) for message in ordered):
            legal.append(assignment)
    return legal


def _locally_valid(message, assignment):
    local_codes = message.codes
    if any(code not in assignment for code in local_codes):
        return False
    local_assignment = tuple(assignment[code] for code in local_codes)
    for row in message.scores:
        if row.assignment == local_assignment:
            return row.valid
    return False


def _score_interpretations(ordered, legal, labels):
    supported_counts = {label: 0 for label in labels}
    records = []
    for assignment in legal:
        totals = {label: [] for label in labels}
        support = {label: True for label in labels}
        fragment_views = []
        for message in ordered:
            row = message.local_view(assignment)
            fragment_views.append((message.segment_id, row))
            for label in labels:
                totals[label].append(row.scores[label])
                support[label] &= row.supported[label]
        total_values = {label: fsum(totals[label]) for label in labels}
        for label in labels:
            if support[label]:
                supported_counts[label] += 1
        records.append({
            'assignment': assignment,
            'totals': total_values,
            'support': support,
            'common': all(support.values()),
            'difference': total_values[labels[0]] - total_values[labels[1]],
            'views': tuple(fragment_views),
        })
    return supported_counts, records


def _extremum(records, key, choose):
    best = records[0]
    for record in records[1:]:
        if _within_tolerance(record[key], best[key]):
            if _lex_key(record['assignment']) < _lex_key(best['assignment']):
                best = record
        elif choose(record[key], best[key]) == record[key]:
            best = record
    return best


def _lex_key(assignment):
    return tuple((code, assignment[code]) for code in sorted(assignment))


def _view(record, labels):
    return ExtremumView(
        assignment=dict(record['assignment']),
        difference=record['difference'],
        totals=dict(record['totals']),
        fragments=record['views'],
    )


def _primary_status(reasons):
    for status in (MISSING_SEGMENTS, DWELL_OVERLAP, BOUNDARY_CONFLICT, NO_INTERPRETATION):
        if status in reasons:
            return status
    return reasons[0]
