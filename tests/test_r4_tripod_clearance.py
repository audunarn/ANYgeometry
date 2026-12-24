"""Clearance walk of one boundary piece (``_piece_clear``): the lift of a repeated enclosure and the segment
enclosure of a repeated parameter range are reused inside one walk, and nothing else changes.

The oracle is the walk as it was before the reuse (``_reference_piece_clear``, a verbatim copy that forms every lift and
segment box again). Both walks run on fresh spans (a span's memo is part of the observable state) behind a spy that
records, at every ``_clear`` call, the engine's operation count and pi state, the boxes and the verdict, and at every
cancellation poll its position. Equal traces mean equal operation charges, renewal, budget refusals, call order and
count; the spans' memos after the walk are compared too.
"""
from __future__ import annotations

import math
from dataclasses import replace

import pytest

from anygeometry import exact_predicates, r4_angular_loop as walk
from anygeometry.arrangement_geometry import LinePath
from anygeometry.exact_predicates import Canonical, _BudgetExhausted
from test_r4_float_cycle_probe import _cuts
from test_r4_rectangular_cylinder import _rectangle

TOLERANCE = 1e-3


@pytest.fixture(autouse=True)
def walk_every_piece(monkeypatch):
    """The walk itself is watched here: no piece is cleared by its kept box instead (``_FarPieces``)."""
    monkeypatch.setattr(walk._FarPieces, "at", lambda self, segment: None)


def _reference_piece_clear(clearance, start, end, piece, check):
    """``_piece_clear`` before the reuse of lifts and segment boxes."""
    if check is not None:
        check()
    if isinstance(piece, walk._Connector):
        piece = piece.box()
    if piece is None:
        return False
    engine = Canonical(1)
    fixed = not isinstance(piece, walk._Span)
    todo = [(walk.Fraction(0), walk.Fraction(1), walk.Fraction(0), walk.Fraction(1), 0)]
    visited = 0
    while todo:
        if check is not None:
            check()
        visited += 1
        if visited > walk._CLEARANCE_VISITS:
            return False
        if engine.operations > walk._RENEW_OPERATIONS:
            engine = Canonical(engine.level)
        s0, s1, t0, t1, depth = todo.pop()
        try:
            box = piece if fixed else walk._hull(piece.uv(engine, engine.box(t0, t1)), piece.uv(engine, engine.box(t0)),
                                                 piece.uv(engine, engine.box(t1)))
            if clearance._clear(engine, walk._segment_box(engine, start, end, s0, s1), box, 0):
                continue
        except _BudgetExhausted:
            pass
        if depth == walk._CLEARANCE_DEPTH:
            return False
        sm, tm = (s0+s1)/2, (t0+t1)/2
        halves = ((t0, t1),) if fixed else ((t0, tm), (tm, t1))
        todo.extend((a, b, c, d, depth+1) for a, b in ((s0, sm), (sm, s1)) for c, d in halves)
    return True


class _Cancelled(Exception):
    pass


class _Spy:
    """The clearance proof, recording what the walk asks of it and the engine state it asks with."""

    def __init__(self, inner, events):
        self.inner, self.events = inner, events

    def _clear(self, engine, segment, box, depth):
        before, unset = engine.operations, engine._pi is None
        try:
            result = self.inner._clear(engine, segment, box, depth)
        except _BudgetExhausted:
            self.events.append(("budget", engine.level, before, unset, segment, box, engine.operations))
            raise
        self.events.append(("clear", engine.level, before, unset, segment, box, result, engine.operations))
        return result


def _at(angle, z):
    return 2.*math.cos(angle), 2.*math.sin(angle), z


def _fixture():
    """Chart, probe segment (8 tolerances up from the bottom arc's station) and the pieces to clear: the four
    spans and four connectors of a cylinder rectangle, and three chords that cross the segment's column just above
    the probe's end (they clear only after refinement, or not within the walk)."""
    domain = _rectangle(.3, 1., 2., 3.)
    chart = domain._stored_angular_chart()
    path = domain.boundaries[0]
    start, end = walk._left_probe_segment(chart, path[0].curve, TOLERANCE, 8)
    pieces = [piece for _, piece in walk._loop_pieces(chart, tuple(range(len(path))), path)]
    for crossing in (.0085, .0100, .0200):
        chord = LinePath(_at(.4, crossing+.004), _at(1.2, crossing-.004))
        pieces.append(walk._curve_spans(chart, chord)[0])
    return chart, start, end, pieces


def _fresh(chart, piece):
    """The same piece with empty memos (a span's memo is state the walk leaves behind)."""
    if isinstance(piece, walk._Connector):
        return walk._Connector(chart, replace(piece.span), replace(piece.following))
    return replace(piece)


def _memos(piece):
    spans = (piece.span, piece.following) if isinstance(piece, walk._Connector) else (piece,)
    return [dict(span._memo) for span in spans]


def _run(function, fixture, index, cancel_at=None):
    chart, start, end, pieces = fixture
    piece = _fresh(chart, pieces[index])
    events, polls = [], [0]

    def check():
        polls[0] += 1
        events.append(("check", polls[0]))
        if polls[0] == cancel_at:
            raise _Cancelled(polls[0])

    spy = _Spy(walk.AngularLoop(chart, (), walk._metric_error(chart.support)), events)
    try:
        outcome = function(spy, start, end, piece, check)
    except _Cancelled as error:     # the only exception a walk may end with here; any other one fails the test
        outcome = ("cancelled", error.args)
    return outcome, events, _memos(piece)


def _same(fixture, index, cancel_at=None):
    expected = _run(_reference_piece_clear, fixture, index, cancel_at)
    actual = _run(walk._piece_clear, fixture, index, cancel_at)
    assert actual[0] == expected[0], index
    assert actual[1] == expected[1], index
    assert actual[2] == expected[2], index
    return expected


def test_every_piece_is_walked_as_before():
    """Verdict, every ``_clear`` call (engine operations and pi state, boxes, verdict), every cancellation poll
    and the spans' memos equal those of the walk that forms every lift again."""
    fixture = _fixture()
    results = [_same(fixture, index) for index in range(len(fixture[3]))]
    verdicts = {result[0] for result in results}
    assert True in verdicts and False in verdicts
    assert sum(event[0] == "clear" for result in results for event in result[1]) > len(results)


@pytest.mark.parametrize("cancel_at", [1, 3, 40])
@pytest.mark.parametrize("index", [0, 4, 8])
def test_cancellation_stops_the_walk_at_the_same_poll(index, cancel_at):
    """A poll that raises ends the walk after the same ``_clear`` calls and leaves the same memos; the polls are
    as many and in the same order as before. A walk with fewer polls than the requested one is not cancelled: it
    ends as the uncancelled walk does (compared above), with its verdict and every poll."""
    fixture = _fixture()
    outcome, events, _ = _same(fixture, index, cancel_at)
    full_outcome, full_events, _ = _same(fixture, index)
    full_polls = sum(event[0] == "check" for event in full_events)
    polls = sum(event[0] == "check" for event in events)
    if cancel_at <= full_polls:
        assert outcome == ("cancelled", (cancel_at,))
        assert events[-1] == ("check", cancel_at)
        assert polls == cancel_at
        assert events == full_events[:len(events)]      # up to the poll that raised, the same walk
    else:
        assert isinstance(outcome, bool)
        assert outcome is full_outcome
        assert polls == full_polls < cancel_at
        assert events == full_events


@pytest.mark.parametrize("renew, limit", [(2_500, 200_000), (400, 200_000), (10**9, 2_500), (10**9, 1_200),
                                          (1_500, 1_800)])
@pytest.mark.parametrize("index", [0, 8])
def test_budget_and_renewal_are_charged_as_before(monkeypatch, index, renew, limit):
    """The operation budget (where a lift runs out of it) and the renewal threshold are met at the same
    operations, with a lowered limit and renewal threshold so that both happen inside a walk."""
    fixture = _fixture()                # first: the chart and the probe are built with the full budget
    monkeypatch.setattr(walk, "_RENEW_OPERATIONS", renew)
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", limit)
    _same(fixture, index)


@pytest.mark.parametrize("index", [0, 8])
def test_a_budget_that_cannot_hold_pi_refuses_every_lift(monkeypatch, index):
    """Spans only (a connector's box is formed before the walk, on an engine of its own, and a refusal there ends
    the piece without a walk). With 60 operations not even pi fits, so every visit is refused at its first lift,
    the proof is never asked and the walk goes straight down to its depth bound: one poll before the walk and one
    per visit, depths 0 to ``_CLEARANCE_DEPTH``. At the full budget the same piece does ask the proof."""
    fixture = _fixture()                # first: the chart and the probe are built with the full budget
    assert isinstance(fixture[3][index], walk._Span)
    _, control, _ = _same(fixture, index)
    assert any(event[0] == "clear" for event in control)
    monkeypatch.setattr(walk, "_RENEW_OPERATIONS", 10**9)
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", 60)
    outcome, events, _ = _same(fixture, index)
    assert outcome is False
    assert not [event for event in events if event[0] in ("clear", "budget")]
    polls = [event for event in events if event[0] == "check"]
    assert len(polls) == walk._CLEARANCE_DEPTH+2
    assert events[-1] == ("check", walk._CLEARANCE_DEPTH+2)


def test_a_renewed_engine_replays_the_lifts_formed_on_the_old_one(monkeypatch):
    """After a renewal the new engine has no pi: its first lift is formed again (and makes pi); the later ones
    replay. The walk of the bottom arc renews many times at this threshold and still equals the old one."""
    fixture = _fixture()
    monkeypatch.setattr(walk, "_RENEW_OPERATIONS", 400)
    _, events, _ = _same(fixture, 0)
    operations = [event[2] for event in events if event[0] in ("clear", "budget")]
    assert any(later < earlier for earlier, later in zip(operations, operations[1:]))


def test_repeated_enclosures_are_lifted_once(monkeypatch):
    """The lifts a walk forms: fewer than before (a visit lifts three boxes, and its four children share two of
    them and the end points), with the same verdicts."""
    fixture = _fixture()                # before the patch: building the chart and the probe lifts too
    counts = [0]
    original = walk._lift

    def counting(engine, chart, point):
        counts[0] += 1
        return original(engine, chart, point)
    monkeypatch.setattr(walk, "_lift", counting)
    totals = {}
    for name, function in (("reference", _reference_piece_clear), ("walk", walk._piece_clear)):
        counts[0] = 0
        verdicts = [_run(function, fixture, index)[0] for index in range(len(fixture[3]))]
        totals[name] = counts[0], verdicts
    assert totals["walk"][1] == totals["reference"][1]
    assert totals["walk"][0] < totals["reference"][0]


class _RefusingLift:
    """``_lift`` that refuses (as a budget refusal does) the FIRST attempt at every third distinct point, the second,
    fifth, ... one in the order the walk first lifts them, and forms every other attempt. Which points refuse depends
    only on that order, which both walks share, not on how often a point is asked for (a walk that replays a lift
    asks less often). Every point is held, so the id of a point is not reused by a later one during the walk."""

    def __init__(self, original):
        self.original = original
        self.held = []          # the distinct points asked for, in order of their first attempt
        self.attempts = {}      # id of a held point -> attempts so far
        self.refused = set()    # ids of the points whose first attempt was refused
        self.retried = 0        # attempts formed at a point that had been refused

    def __call__(self, engine, chart, point):
        key = id(point)
        if key not in self.attempts:
            self.held.append(point)
            self.attempts[key] = 0
        self.attempts[key] += 1
        if self.attempts[key] == 1 and len(self.held) % 3 == 2:
            self.refused.add(key)
            raise _BudgetExhausted()
        lifted = self.original(engine, chart, point)
        if key in self.refused:
            self.retried += 1
        return lifted


def test_a_refused_lift_is_not_kept(monkeypatch):
    """A lift that raised is attempted again at its next visit, as before: a third of the points refuse their
    first attempt and form at the later ones. Verdicts, ``_clear`` calls with their operation counts, polls and
    memos equal those of the walk that forms every lift again, and both walks meet the same refusals."""
    fixture = _fixture()                # before the patch: building the chart and the probe lifts too
    original = walk._lift
    results = {}
    for name, function in (("reference", _reference_piece_clear), ("walk", walk._piece_clear)):
        runs = []
        for index in (0, 8):
            flaky = _RefusingLift(original)
            monkeypatch.setattr(walk, "_lift", flaky)       # one per piece, so each has its own held points
            runs.append((_run(function, fixture, index), flaky))
        results[name] = runs
    for (expected, reference), (actual, walked) in zip(results["reference"], results["walk"], strict=True):
        assert actual == expected
        assert reference.refused and walked.refused         # a refusal was met ...
        assert len(walked.held) == len(reference.held)      # ... at the same points
        assert len(walked.refused) == len(reference.refused)
    for name in ("reference", "walk"):
        # ... and a refused point was formed at a later attempt (not kept, not skipped).
        assert sum(flaky.retried for _, flaky in results[name]) > 0


def test_arrangement_decisions_and_polls_are_unchanged(monkeypatch):
    """The whole route (``certified_left_probe`` through ``arrange_material``): cells, their holes and the number
    of cancellation polls equal those with the old walk in its place."""
    from anygeometry.material_arrangement import arrange_material

    def arrange():
        polls = [0]

        def poll():
            polls[0] += 1
            return False
        domain, traces = _cuts(3)
        arranged = arrange_material(domain, traces, tolerance=TOLERANCE, area_tolerance=1e-8, cancellation_check=poll)
        return [len(cell.holes) for cell in arranged.cells], polls[0]

    actual = arrange()
    monkeypatch.setattr(walk, "_piece_clear", _reference_piece_clear)
    expected = arrange()
    assert actual == expected
    assert len(actual[0]) == 4


# ---- reuse across the pieces of one probe step, and of the probes on one ``ProbePieces``
#
# Run through the production path (``certified_left_probe`` on ``ProbePieces``) against two oracles: the walk with no
# reuse at all (``_reference_piece_clear``) and the walk as it was with reuse inside one piece only
# (``_previous_piece_clear``: the same function on a clearance without a memo, which is how a direct call without a
# context runs). Every probe step is tried (the decision is never made), so each step walks its pieces and the
# steps are distinct segments. Steps of 6, 4 and 2 tolerances stay clear of the crossing chords of ``_fixture``.

_CURRENT = walk._piece_clear
_ORIGINAL_CLEAR = walk.AngularLoop._clear
_ORIGINAL_SEGMENT = walk._segment_box
_ORIGINAL_LIFT = walk._lift
_STEPS = (6, 4, 2)


class _NoMemo:
    """A clearance stand-in without a memo: its walks form every segment box and lift themselves."""

    def __init__(self, inner):
        self.inner = inner

    def _clear(self, *args, **kwargs):
        return self.inner._clear(*args, **kwargs)


def _previous_piece_clear(clearance, start, end, piece, check):
    return _CURRENT(_NoMemo(clearance), start, end, piece, check)


def _limited(function, limit):
    """``function`` with the operation limit lowered for the walk only (the probe itself is built at the full one)."""
    def piece_clear(clearance, start, end, piece, check):
        full = exact_predicates._MAX_OPERATIONS
        exact_predicates._MAX_OPERATIONS = limit
        try:
            return function(clearance, start, end, piece, check)
        finally:
            exact_predicates._MAX_OPERATIONS = full
    return piece_clear


def _probe_setup():
    domain = _rectangle(.3, 1., 2., 3.)
    return domain._stored_angular_chart(), domain.boundaries[0]


def _probe_pieces(chart, path):
    """Fresh ``ProbePieces`` (fresh spans, so no memo of an earlier walk) of the rectangle's cycle and the three
    chords of ``_fixture``, with the axial index already built (no walk then polls for it)."""
    entries = list(walk._loop_pieces(chart, tuple(range(len(path))), path))
    for crossing in (.0085, .0100, .0200):
        entries.append((None, walk._curve_spans(chart, LinePath(_at(.4, crossing+.004), _at(1.2, crossing-.004)))[0]))
    pieces = walk.ProbePieces(entries)
    pieces.axial_index
    return pieces


def _spans(pieces):
    found = {}
    for _, piece in pieces:
        for span in ((piece.span, piece.following) if isinstance(piece, walk._Connector) else (piece,)):
            found[id(span)] = span
    return list(found.values())


def _probe_run(monkeypatch, function, chart, path, pieces, *, cancel_at=None, lift=None):
    """``certified_left_probe`` of the first edge of ``path`` over ``pieces`` with ``function`` as its walk, recording
    the outcome, every ``_clear`` call (engine operations and pi state, boxes, verdict), every poll, the probes
    offered to ``decide``, the segment boxes formed, the lifts formed, and the clearance loops and step contexts the
    walks were given."""
    events, polls, probes, segments, held, loops, contexts, lifts = [], [0], [], [], [], [], [], [0]
    walking = [False]       # ``lift`` replaces the lift of a piece walk only, not that of the probe's construction

    def check():
        polls[0] += 1
        events.append(("check", polls[0]))
        if polls[0] == cancel_at:
            raise _Cancelled(polls[0])

    def clear(self, engine, uv, enclosure, tolerance, radial_error=0, *, radii=None):
        before, unset = engine.operations, engine._pi is None
        try:
            result = _ORIGINAL_CLEAR(self, engine, uv, enclosure, tolerance, radial_error, radii=radii)
        except _BudgetExhausted:
            events.append(("budget", engine.level, before, unset, uv, enclosure, engine.operations))
            raise
        events.append(("clear", engine.level, before, unset, uv, enclosure, result, engine.operations))
        return result

    def segment_box(engine, start, end, lower, upper):
        held.append((start, end))          # held, so the ids below are not reused
        segments.append((id(start), id(end), lower, upper))
        return _ORIGINAL_SEGMENT(engine, start, end, lower, upper)

    def lifted(engine, chart_, point):
        lifts[0] += 1
        return (lift if lift is not None and walking[0] else _ORIGINAL_LIFT)(engine, chart_, point)

    def piece_clear(clearance, start, end, piece, check_):
        if all(loop is not clearance for loop in loops):
            loops.append(clearance)
        context = clearance._memo.get(walk._STEP_SEGMENTS)
        if context is not None and all(context is not other for other in contexts):
            contexts.append(context)
        walking[0] = True
        try:
            return function(clearance, start, end, piece, check_)
        finally:
            walking[0] = False

    def decide(probe):
        probes.append(probe)
        return None

    with monkeypatch.context() as patch:
        patch.setattr(walk, "_PROBE_STEPS", _STEPS)
        patch.setattr(walk.AngularLoop, "_clear", clear)
        patch.setattr(walk, "_segment_box", segment_box)
        patch.setattr(walk, "_lift", lifted)
        patch.setattr(walk, "_piece_clear", piece_clear)
        try:
            outcome = walk.certified_left_probe(chart, path[0].curve, pieces, 0, TOLERANCE, decide, check=check)
        except _Cancelled as error:
            outcome = ("cancelled", error.args)
        except walk.TrimMembershipRefusal as refusal:
            outcome = ("refused", str(refusal))
    return {"outcome": outcome, "events": events, "probes": probes, "segments": segments, "held": held,
            "loops": loops, "contexts": contexts, "lifts": lifts[0], "polls": polls[0],
            "memos": [_memos(piece) for _, piece in pieces]}


def _same_probe(actual, expected, memos=True):
    for key in ("outcome", "events", "probes") + (("memos",) if memos else ()):
        assert actual[key] == expected[key], key


def _by_step(run):
    """The ranges ``(lower, upper)`` of the segment boxes formed, per probe step, in order."""
    steps = {}
    for start, end, lower, upper in run["segments"]:
        steps.setdefault((start, end), []).append((lower, upper))
    return list(steps.values())


def test_probe_steps_walk_as_before_and_form_each_segment_box_once(monkeypatch):
    """Outcome, every ``_clear`` call with its operation count and pi state, every poll and the spans' memos equal
    those of both old walks. Each step forms the box of a parameter range once for all its pieces (the first, the
    root, by ``certified_left_probe`` itself, which it needs for the index), and the next step forms its own; the
    previous walk formed it again for every piece. The lifts shared by the steps are formed once."""
    chart, path = _probe_setup()
    runs = {name: _probe_run(monkeypatch, function, chart, path, _probe_pieces(chart, path))
            for name, function in (("reference", _reference_piece_clear), ("previous", _previous_piece_clear),
                                   ("current", _CURRENT))}
    current, previous = runs["current"], runs["previous"]
    _same_probe(previous, runs["reference"])
    _same_probe(current, runs["reference"])
    steps, before = _by_step(current), _by_step(previous)
    assert len(steps) == len(before) == len(_STEPS)
    assert all(len(ranges) == len(set(ranges)) for ranges in steps)
    assert any(len(ranges) > len(set(ranges)) for ranges in before)
    assert [set(ranges) for ranges in steps] == [set(ranges) for ranges in before]   # the same ranges, once each
    assert len(current["segments"]) < len(previous["segments"])
    assert current["lifts"] < previous["lifts"]
    # One clearance loop, a context per step bound to that step's own boxes, nothing left in the loop afterwards.
    assert len(current["loops"]) == 1 and current["loops"][0]._memo == {}
    assert len(current["contexts"]) == len(steps)
    for context, ranges in zip(current["contexts"], steps, strict=True):
        assert set(context.boxes) == set(ranges)
        assert any(context.start is start and context.end is end for start, end in current["held"])
    assert len({id(context) for context in current["contexts"]}) == len(steps)


@pytest.mark.parametrize("cancel_at", [5, 30, 120])
def test_a_cancelled_probe_leaves_nothing_that_changes_the_next(monkeypatch, cancel_at):
    """A poll that raises ends the probe where it ended before, with the shared state released. The same pieces
    probed again then give what the old walk gives on pieces that went through the same two probes."""
    chart, path = _probe_setup()
    results = {}
    for name, function in (("previous", _previous_piece_clear), ("current", _CURRENT)):
        pieces = _probe_pieces(chart, path)
        cancelled = _probe_run(monkeypatch, function, chart, path, pieces, cancel_at=cancel_at)
        results[name] = cancelled, _probe_run(monkeypatch, function, chart, path, pieces)
        assert all(loop._memo == {} for run in results[name] for loop in run["loops"])
    for actual, expected in zip(results["current"], results["previous"], strict=True):
        _same_probe(actual, expected)
    assert results["current"][0]["outcome"] == ("cancelled", (cancel_at,)) or results["current"][0]["polls"] < cancel_at


def test_probes_on_one_arrangement_share_lifts_until_a_span_is_dropped(monkeypatch):
    """A second probe on the same ``ProbePieces`` forms fewer lifts than the old walk does and decides as it does.
    Every shared entry holds its span and the very point that span's memo returned. After the spans' memos are
    dropped (``AngularLoop._drop_if_changed`` does this) nothing stale is replayed: the probe forms as many lifts as
    the first did."""
    chart, path = _probe_setup()
    runs, stores = {}, {}
    for name, function in (("previous", _previous_piece_clear), ("current", _CURRENT)):
        pieces = _probe_pieces(chart, path)
        # A connector forms its own two endpoint lifts once, independently of the span memos.
        # Keep those boxes warm and the span memos cold on both sides of the drop.
        for _, piece in pieces:
            if isinstance(piece, walk._Connector):
                piece.box()
        for span in _spans(pieces):
            span._memo.clear()
        first = _probe_run(monkeypatch, function, chart, path, pieces)
        second = _probe_run(monkeypatch, function, chart, path, pieces)
        for span in _spans(pieces):
            span._memo.clear()
        third = _probe_run(monkeypatch, function, chart, path, pieces)
        runs[name], stores[name] = (first, second, third), pieces
    for actual, expected in zip(runs["current"], runs["previous"], strict=True):
        _same_probe(actual, expected)
    first, second, third = runs["current"]
    assert second["lifts"] < runs["previous"][1]["lifts"]
    assert third["lifts"] == first["lifts"]
    assert {id(context) for context in first["contexts"]}.isdisjoint(id(context) for context in second["contexts"])
    assert stores["previous"]._lift_store == {}                       # a walk without a context never writes it
    store, spans = stores["current"]._lift_store, {id(span): span for span in _spans(stores["current"])}
    assert 0 < len(store) <= walk._PROBE_LIFTS
    live = []
    for key, (span, point, charged, uv) in store.items():
        assert spans[id(span)] is span and key[0] == id(span) and key[3] == id(point) and charged > 0
        if any(isinstance(found, tuple) and found and found[0] is point for found in span._memo.values()):
            live.append(key)
    # The entries formed after the drop name the spans' new points; the older ones are still held, never matched.
    assert live and len(live) < len(store)


def test_the_shared_stores_are_bounded(monkeypatch):
    """With the bounds lowered the walks still decide and charge as the old one, and keep to them."""
    monkeypatch.setattr(walk, "_PROBE_LIFTS", 3)
    monkeypatch.setattr(walk, "_STEP_SEGMENT_BOXES", 2)
    chart, path = _probe_setup()
    pieces = _probe_pieces(chart, path)
    current = _probe_run(monkeypatch, _CURRENT, chart, path, pieces)
    previous = _probe_run(monkeypatch, _previous_piece_clear, chart, path, _probe_pieces(chart, path))
    _same_probe(current, previous)
    assert 0 < len(pieces._lift_store) <= 3
    assert current["contexts"] and all(len(context.boxes) <= 2 for context in current["contexts"])


def test_lifts_kept_under_a_lowered_limit_replay_the_charges_of_the_full_one(monkeypatch):
    """A probe whose walks run out of operations (lifts refused part way, never kept) and then the same pieces
    probed at the full limit: both probes equal those of the old walk on pieces with the same two probes."""
    chart, path = _probe_setup()
    results = {}
    for name, function in (("previous", _previous_piece_clear), ("current", _CURRENT)):
        pieces = _probe_pieces(chart, path)
        limited = _probe_run(monkeypatch, _limited(function, 2_500), chart, path, pieces)
        results[name] = limited, _probe_run(monkeypatch, function, chart, path, pieces)
    for actual, expected in zip(results["current"], results["previous"], strict=True):
        _same_probe(actual, expected)


def test_refused_lifts_are_attempted_again_through_the_shared_stores(monkeypatch):
    """A third of the points refuse their first lift (``_RefusingLift``): the probe meets the same refusals at the
    same points, and forms them later, as the walk with no reuse does."""
    chart, path = _probe_setup()
    results = {}
    for name, function in (("reference", _reference_piece_clear), ("current", _CURRENT)):
        flaky = _RefusingLift(_ORIGINAL_LIFT)
        results[name] = _probe_run(monkeypatch, function, chart, path, _probe_pieces(chart, path), lift=flaky), flaky
    _same_probe(results["current"][0], results["reference"][0])
    reference, current = results["reference"][1], results["current"][1]
    assert reference.refused and current.refused
    assert len(current.held) == len(reference.held) and len(current.refused) == len(reference.refused)
    assert current.retried > 0


def _chord_span(chart):
    return walk._curve_spans(chart, LinePath(_at(.4, .014), _at(1.2, .006)))[0]


def _uv(span, shared, t):
    engine = Canonical(1)
    engine.pi()                     # a lift that makes pi is not kept; this one finds it made
    start = engine.operations
    uv = walk._span_uv(engine, span, t, {}, shared)
    return uv, engine.operations-start


def test_a_shared_lift_is_replayed_for_the_same_span_and_copy_only(monkeypatch):
    """The lift of a point is replayed, with its charges, to the span that formed it and to no other span or chart
    copy, even one of equal data (its own memo gives its own points)."""
    chart, _ = _probe_setup()
    span = _chord_span(chart)
    twin, shifted = replace(span), replace(span, copy=1)
    t = exact_predicates.Box(walk.Fraction(1, 4), walk.Fraction(3, 4))
    lifts = [0]

    def counting(engine, chart_, point):
        lifts[0] += 1
        return _ORIGINAL_LIFT(engine, chart_, point)
    monkeypatch.setattr(walk, "_lift", counting)
    shared = {}
    _uv(span, None, t)                  # forms the span's point (its memo, whose hits charge nothing)
    assert lifts[0] == 1
    formed = _uv(span, shared, t)
    assert lifts[0] == 2 and len(shared) == 1 and formed[1] > 0
    assert any(walk._projection_inputs(chart) in key for key in shared)
    assert _uv(span, shared, t) == formed and lifts[0] == 2                  # replayed, the same charges
    assert _uv(twin, shared, t)[0] == formed[0] and lifts[0] == 3 and len(shared) == 2   # another span: formed itself
    moved = _uv(shifted, shared, t)
    assert lifts[0] == 4 and len(shared) == 3 and moved[0][0] != formed[0][0]    # another chart copy: formed itself
    assert moved[0] == _uv(replace(span, copy=1), None, t)[0]               # what it forms without the store


def test_a_poll_changing_the_chart_invalidates_both_lift_lookups():
    chart, _ = _probe_setup()
    span = _chord_span(chart)
    engine = Canonical(1)
    engine.pi()
    t = engine.box(walk.Fraction(1, 4), walk.Fraction(3, 4))
    local, shared = {}, {}
    before = walk._span_uv(engine, span, t, local, shared)
    assert local and shared
    height = chart.support.height
    try:
        object.__setattr__(chart.support, "height", 2*height)
        expected = span.uv(engine, t)
        assert expected != before
        assert walk._span_uv(engine, span, t, local, shared) == expected
        object.__setattr__(chart.support, "height", 3*height)
        assert walk._span_uv(engine, span, t, {}, shared) == span.uv(engine, t) != expected
    finally:
        object.__setattr__(chart.support, "height", height)


def test_a_lift_or_projection_past_the_operation_limit_is_not_kept(monkeypatch):
    """A fallback inside a calculation may recover an overshoot of the limit; a replay would not reproduce it, so
    neither ``_span_uv`` nor ``AngularLoop._patch`` keeps a result that ended past the limit."""
    chart, _ = _probe_setup()
    span = _chord_span(chart)
    t = exact_predicates.Box(walk.Fraction(1, 4), walk.Fraction(3, 4))
    uv = tuple(exact_predicates.Box(walk.Fraction(value), walk.Fraction(value)) for value in (.4, .01))
    original_patch = walk._local_patch

    def overshoot(engine):
        engine.operations = exact_predicates._MAX_OPERATIONS+1

    def lift(engine, chart_, point):
        formed = _ORIGINAL_LIFT(engine, chart_, point)
        overshoot(engine)
        return formed

    def patch(engine, chart_, uv_):
        formed = original_patch(engine, chart_, uv_)
        overshoot(engine)
        return formed

    def kept(walk_name, replacement):
        with monkeypatch.context() as scoped:
            if replacement is not None:
                scoped.setattr(walk, walk_name, replacement)
            engine = Canonical(1)
            engine.pi()
            lifts, shared = {}, {}
            walk._span_uv(engine, replace(span), t, lifts, shared)
            loop = walk.AngularLoop(chart, (), walk._metric_error(chart.support))
            engine = Canonical(1)
            engine.pi()
            loop._patch(engine, uv)
            return len(lifts), len(shared), len(loop._memo.get("patch") or ())
    assert kept("_lift", None) == (1, 1, 1)
    assert kept("_lift", lift) == (0, 0, 1)
    assert kept("_local_patch", patch) == (1, 1, 0)


def test_a_step_context_is_read_only_for_its_own_segment():
    """A direct walk reads the segment boxes of a context only when it is bound to the very boxes of its segment
    (equal ones in other objects are another segment) and forms them itself otherwise; the context spares exactly
    the root box."""
    chart, start, end, pieces = _fixture()
    root = walk._segment_box(None, start, end, walk.Fraction(0), walk.Fraction(1))
    wrong = (exact_predicates.Box(walk.Fraction(0), walk.Fraction(0)),) * 2

    def walked(context, index=4):
        clearance = walk.AngularLoop(chart, (), walk._metric_error(chart.support))
        if context is not None:
            clearance._memo[walk._STEP_SEGMENTS] = context
        calls = []

        def segment_box(engine, start_, end_, lower, upper):
            calls.append((lower, upper))
            return _ORIGINAL_SEGMENT(engine, start_, end_, lower, upper)
        original, walk._segment_box = walk._segment_box, segment_box
        try:
            return walk._piece_clear(clearance, start, end, _fresh(chart, pieces[index]), None), calls
        finally:
            walk._segment_box = original
    alone = walked(None)
    assert (walk.Fraction(0), walk.Fraction(1)) in alone[1]
    assert walked(walk._StepSegments((start[0], start[1]), (end[0], end[1]), wrong)) == alone   # equal, not the same
    assert walked(walk._StepSegments(start, (end[0], end[1]), wrong)) == alone
    used = walked(walk._StepSegments(start, end, root))
    assert used[0] == alone[0] and used[1] == [call for call in alone[1] if call != (0, 1)]


@pytest.mark.parametrize("shortfall", [0, 1])
def test_shared_lift_at_the_budget_limit_with_nested_records(monkeypatch, shortfall):
    chart, _ = _probe_setup()
    span = _chord_span(chart)
    t = exact_predicates.Box(walk.Fraction(1, 4), walk.Fraction(3, 4))
    shared = {}
    _uv(span, None, t)  # warm only the point enclosure
    uv, cost = _uv(span, shared, t)
    assert cost > 0 and shared

    def measured(reuse):
        engine = Canonical(1)
        engine.pi()
        start = engine.operations
        calls = []

        def counted(*args):
            calls.append(1)
            return _ORIGINAL_LIFT(*args)

        with monkeypatch.context() as patch:
            patch.setattr(walk, "_lift", counted)
            patch.setattr(exact_predicates, "_MAX_OPERATIONS", start+cost-shortfall)
            outer = exact_predicates._begin_record(engine)
            inner = exact_predicates._begin_record(engine)
            try:
                value = walk._span_uv(engine, span, t, {}, shared) if reuse else span.uv(engine, t)
            except _BudgetExhausted:
                value = None
            finally:
                exact_predicates._end_record(inner)
                exact_predicates._end_record(outer)
        assert inner[1:] == outer[1:] and inner[1] > 0
        assert len(calls) == (1 if shortfall or not reuse else 0)
        return value, engine.operations-start, inner[1:]

    original = measured(False)
    assert original[0] == (None if shortfall else uv)
    assert measured(True) == original
