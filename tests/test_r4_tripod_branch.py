"""Non-angular branch band proof (``_prove_branch_band``): the ruling and ``Q2`` enclosures formed once per box and level,
and a whole band walk replayed inside one arrangement attempt, change nothing but the arithmetic they skip.

Fixture: the ruled plane ``z = 0`` with rulings ``(s, u, 0)`` (``P(u) = (0, u, 0)``, ``D = (1, 0, 0)``), the sphere
``|x|^2 = 1`` as the second support and the chart ``u in [-1/2, 1/2]``: the branch ``s = branch*sqrt(1 - u^2)`` is an arc
of the unit circle, real over the whole chart. The plane ``x = 933/1000`` is within about 0.067 of it (a plane against
an affine linear chart, so the exact identity ``Q3 = b s + c(u)`` is read too). ``_data`` builds the branch data without
a curve (only what the proof reads).

The oracle ``_reference`` is the proof as it was before both reuses: the loop verbatim, every reader forming the ruling
and ``Q2`` enclosures again, no store. Parity means the same outcome (or exception), the same cancellation polls and the
same engine operation counts and results at every ``complex``/``bounds``/``_form_value`` step, also at every budget.
"""
from __future__ import annotations

import contextvars
from contextlib import contextmanager
from fractions import Fraction as F
from types import SimpleNamespace

import pytest

from anygeometry import exact_predicates, material_arrangement
from anygeometry import r4_legacy_member_support as walk
from anygeometry.exact_predicates import Box, Canonical, _BudgetExhausted

OFFSET = F(933, 1000)
TIGHT = F(7, 100)       # the chart's whole-box enclosure fails it; the half charts pass
LOOSE = F(1, 10)        # every one of the 16 pieces passes at level 0


# ------------------------------------------------------------------------------------------------ the oracle

def _reference(data, other, other_form, tol, check, pieces=16):
    """``_prove_branch_band`` of a plane before the ruling share and the walk replay (the loop verbatim)."""
    limit = tol*tol*sum(F(v)**2 for v in other.axis)
    flat2 = [v for row in data.second_form[0] for v in row]+list(data.second_form[1])+[data.second_form[2]]
    flat3 = [v for row in other_form[0] for v in row]+list(other_form[1])+[other_form[2]]
    pivot = max(range(len(flat2)), key=lambda k: abs(flat2[k]))
    ratio = flat3[pivot]/flat2[pivot] if flat2[pivot] else F(0)
    difference = (tuple(tuple(other_form[0][i][j]-ratio*data.second_form[0][i][j] for j in range(3))
                        for i in range(3)),
                  tuple(other_form[1][i]-ratio*data.second_form[1][i] for i in range(3)),
                  other_form[2]-ratio*data.second_form[2])
    plane = None
    if (other.kind == "plane" and not data.angular and data.curve.parameterization == "linear"
            and len(data.power) == 2):
        a, b, c = data.abc_polynomials(other_form)
        if walk._pzero(a) and len(b) == 1 and walk._real_over_chart(data, check):
            plane = b[0], c
    quotient = walk._BandQuotient(data, other_form)
    pending = [(0, Box(F(k, pieces), F(k+1, pieces))) for k in reversed(range(pieces))]
    budget = walk.BAND_BOXES
    while pending:
        depth, box = pending.pop()
        budget -= 1
        if budget < 0:
            walk._refuse("the branch is not proved within the tolerance band of the support (box budget)")
        decided = False
        for level in (range(walk.L_MAX+1) if depth == 0 else (0, walk.L_MAX)):
            check()
            engine = Canonical(level)
            try:
                if depth and quotient.complex(engine, box):
                    decided = True
                    break
                u, p, d, root = walk._branch_ruling(data, engine, box)
                value = walk._form_value(engine, difference,
                                         tuple(engine.add(p[i], engine.mul(root, d[i])) for i in range(3)))
                if max(value.lo*value.lo, value.hi*value.hi) <= limit:
                    decided = True
                    break
                if plane is not None:
                    slope, coefficients = plane
                    residual = engine.box(F(0))
                    for coefficient in reversed(coefficients):
                        residual = engine.add(engine.mul(residual, u), coefficient)
                    value = engine.add(residual, engine.mul(slope, root))
                    if max(value.lo*value.lo, value.hi*value.hi) <= limit:
                        decided = True
                        break
            except _BudgetExhausted:
                pass
            if depth == 0 and level < walk.L_MAX:
                continue
            try:
                lower, upper, real = quotient.bounds(engine, box)
            except _BudgetExhausted:
                continue
            if upper <= limit:
                decided = True
                break
            if real and lower > limit:
                walk._refuse("the branch is proved outside the residual tolerance band |Q|/scale <= tol of the support")
        if decided:
            continue
        if depth == walk.BAND_DEPTH:
            walk._refuse("the branch is not proved within the tolerance band of the support")
        middle = (box.lo+box.hi)/2
        pending.append((depth+1, Box(middle, box.hi)))
        pending.append((depth+1, Box(box.lo, middle)))


# ------------------------------------------------------------------------------------------------ fixtures

def _data(branch=1, start=F(-1, 2), sweep=F(1), radius_squared=F(1)):
    data = object.__new__(walk._Branch)
    data.curve = SimpleNamespace(parameterization="linear")
    data.angular = False
    data.origin = (F(0), F(0), F(0))
    data.power = [(F(0), F(0), F(0)), (F(0), F(1), F(0))]
    data.direction = (F(1), F(0), F(0))
    data.start, data.sweep, data.branch = start, sweep, branch
    data.second_form = (tuple(tuple(F(int(i == j)) for j in range(3)) for i in range(3)), (F(0), F(0), F(0)),
                        -radius_squared)
    data.transform = None
    data.linear2 = walk._pzero(data.abc_polynomials(data.second_form)[0])
    return data


def _plane(offset=OFFSET):
    zero = (F(0), F(0), F(0))
    return SimpleNamespace(kind="plane", axis=(1., 0., 0.)), ((zero, zero, zero), (F(1, 2), F(0), F(0)), -offset)


@pytest.fixture(autouse=True)
def _walk_only(monkeypatch):
    """The proof tried before the walk (``tests/test_plane_band_at_once.py``) decides nothing here: this file is about
    the walk."""
    monkeypatch.setattr(walk, "_plane_band_proved", lambda *_: False)


class _Probe:
    """What the proof did: ``abc`` formations of ``Q2`` coefficient boxes, and every ``complex``/``bounds``/
    ``_form_value`` step with the engine's operation count before and after."""

    def __init__(self):
        self.abc, self.ops = 0, []


@pytest.fixture
def probe(monkeypatch):
    probe = _Probe()
    complex_, bounds, value, abc = (walk._BandQuotient.complex, walk._BandQuotient.bounds, walk._form_value,
                                    walk._Branch.abc_boxes)

    def watched(name, engine, call):
        before = engine.operations
        try:
            result = call()
        except Exception as error:
            probe.ops.append((name, engine.level, before, engine.operations, type(error)))
            raise
        probe.ops.append((name, engine.level, before, engine.operations, result))
        return result

    def counted(self, *args):
        probe.abc += 1
        return abc(self, *args)
    monkeypatch.setattr(walk._BandQuotient, "complex",
                        lambda self, engine, box, *share: watched("complex", engine,
                                                                  lambda: complex_(self, engine, box, *share)))
    monkeypatch.setattr(walk._BandQuotient, "bounds",
                        lambda self, engine, box, *share: watched("bounds", engine,
                                                                  lambda: bounds(self, engine, box, *share)))
    monkeypatch.setattr(walk, "_form_value",
                        lambda engine, form, y: watched("value", engine, lambda: value(engine, form, y)))
    monkeypatch.setattr(walk._Branch, "abc_boxes", counted)
    return probe


class _Stop(Exception):
    pass


def _call(probe, proof, data=None, tol=TIGHT, pieces=16, *, offset=OFFSET, hook=None, stop_at=None, error=None):
    """One proof; ``hook(poll, data)`` runs inside every poll, ``error`` is raised at poll ``stop_at``."""
    data = _data() if data is None else data
    other, form = _plane(offset)
    probe.abc, probe.ops, polls = 0, [], [0]

    def check():
        polls[0] += 1
        if hook is not None:
            hook(polls[0], data)
        if polls[0] == stop_at:
            raise error
    try:
        proof(data, other, form, tol, check, pieces)
        outcome = None
    except Exception as caught:
        outcome = ("raised", type(caught), str(caught), caught)
    return SimpleNamespace(outcome=outcome, polls=polls[0], ops=list(probe.ops), abc=probe.abc)


def _same(actual, expected):
    assert actual.outcome is None if expected.outcome is None else actual.outcome[:3] == expected.outcome[:3]
    assert actual.polls == expected.polls
    assert actual.ops == expected.ops


@contextmanager
def _setting(module, name, value):
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


class _Flip:
    """Sets ``module.name`` at the ``at``-th poll (a caller's callback changing a setting mid-proof)."""

    def __init__(self, module, name, value, at=2):
        self.module, self.name, self.value, self.at, self.old = module, name, value, at, getattr(module, name)

    def __call__(self, poll, data):
        if poll == self.at:
            setattr(self.module, self.name, self.value)

    def restore(self):
        setattr(self.module, self.name, self.old)


# ------------------------------------------------------------------------------------------------ layer 1

@pytest.mark.parametrize("branch", (1, -1))
@pytest.mark.parametrize("tol,pieces", ((TIGHT, 1), (LOOSE, 16), (TIGHT, 3), (F(1, 4), 2)))
def test_shared_ruling_equals_the_reference(probe, branch, tol, pieces):
    """Outcome, polls and every step's operation counts and results equal those of the proof that forms the ruling and
    ``Q2`` enclosures at every reader (the sibling's own sign and root included: both branch signs)."""
    expected = _call(probe, _reference, _data(branch), tol, pieces)
    actual = _call(probe, walk._prove_branch_band, _data(branch), tol, pieces)
    _same(actual, expected)


def test_ruling_is_formed_once_per_box_and_level(probe):
    """Actual activation: on the whole-chart box the point test fails at every level, so at the last level the primary
    ruling, ``bounds()`` and the sibling's points all read the same enclosures; and a half chart reads them in
    ``complex()`` and the ruling alike."""
    expected = _call(probe, _reference, _data(), TIGHT, 1)
    actual = _call(probe, walk._prove_branch_band, _data(), TIGHT, 1)
    _same(actual, expected)
    assert any(step[0] == "bounds" for step in actual.ops)
    assert expected.abc-actual.abc >= 2


@pytest.mark.parametrize("branch", (1, -1))
@pytest.mark.parametrize("pieces", (1, 3))
def test_every_budget_is_exhausted_at_the_same_operation(probe, monkeypatch, branch, pieces):
    """The replayed charges exhaust the engine exactly where forming the enclosures again does: equal outcomes, polls
    and per-step operation counts at every operation budget around the proof's own counts."""
    monkeypatch.setattr(walk, "BAND_BOXES", 24)
    exhausted = False
    for limit in range(20, 300, 5):
        monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", limit)
        expected = _call(probe, _reference, _data(branch), TIGHT, pieces)
        actual = _call(probe, walk._prove_branch_band, _data(branch), TIGHT, pieces)
        _same(actual, expected)
        exhausted = exhausted or any(step[-1] is _BudgetExhausted for step in expected.ops)
    assert exhausted                # the sweep does reach budget exhaustion inside the steps


def test_a_replay_exhausts_the_engine_where_forming_again_does(monkeypatch):
    data, box = _data(), Box(F(0), F(1))
    engine = Canonical(0)
    share = walk._BandRuling(data, engine, box)
    walk._ruling_enclosures(data, engine, box, share)
    formed = engine.operations
    assert formed > 4 and share.charges == formed
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", formed+formed//2)
    reference = Canonical(0)
    reference.operations = formed
    for engine_, shared in ((engine, share), (reference, None)):
        with pytest.raises(_BudgetExhausted):
            walk._ruling_enclosures(data, engine_, box, shared)
    assert engine.operations == reference.operations == formed+formed//2+1


def test_a_failed_formation_is_not_kept(probe, monkeypatch):
    """A formation that exhausted the budget leaves nothing: the next reader forms (and exhausts) it again."""
    engine = Canonical(0)
    data = _data()
    share = walk._BandRuling(data, engine, Box(F(0), F(1)))
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", 5)
    for _ in range(2):
        with pytest.raises(_BudgetExhausted):
            walk._ruling_enclosures(data, engine, share.box, share)
        assert share.found is None
    monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", 200_000)
    engine = Canonical(0)
    share = walk._BandRuling(data, engine, Box(F(0), F(1)))
    first = walk._ruling_enclosures(data, engine, share.box, share)
    after = engine.operations
    second = walk._ruling_enclosures(data, engine, share.box, share)
    assert second is first and engine.operations == 2*after       # the replay charges what forming charged
    fresh = Canonical(0)
    assert walk._ruling_enclosures(data, fresh, share.box) == first and fresh.operations == after


def test_the_share_is_only_for_its_own_engine_box_and_inputs():
    data, engine, box = _data(), Canonical(0), Box(F(0), F(1))
    share = walk._band_ruling(data, engine, box)
    assert share is not None
    sibling = walk.copy(data)
    sibling.branch = -1
    assert share.admits(data, engine, box) and share.admits(sibling, engine, box)
    assert not share.admits(data, Canonical(0), box)
    assert not share.admits(data, engine, Box(F(0), F(1)))             # an equal box that is not the very one
    moved = walk.copy(data)
    moved.power = list(data.power)                                      # equal, but not the one the share holds
    assert not share.admits(moved, engine, box)
    angular = walk.copy(data)
    angular.angular = True
    assert walk._band_ruling(angular, engine, box) is None

    class Hooked(Canonical):
        pass
    assert walk._band_ruling(data, Hooked(0), box) is None              # a subclass keeps the original route
    hooked = Canonical(0)
    hooked._charge = lambda: None
    assert walk._band_ruling(data, hooked, box) is None


# ------------------------------------------------------------------------------------------------ layer 2

def test_the_same_walk_in_one_attempt_is_replayed(probe):
    """Actual activation: the second proof of equal exact inputs (fresh objects) forms no enclosure at all, makes the
    first proof's polls and reaches its outcome; the record is the per-box decided level."""
    expected = _call(probe, _reference, _data(), LOOSE, 16)
    with walk._arrangement_band_scope() as store:
        first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        assert len(store.traces) == 1 and list(store.traces.values()) == [(0,)*16]
        second = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert first.outcome is None and expected.outcome is None
    assert first.abc > 0 and second.abc == 0
    assert second.outcome is None and second.polls == first.polls == expected.polls


@pytest.mark.parametrize("branch,tol,pieces", ((1, TIGHT, 1), (1, TIGHT, 3), (-1, TIGHT, 2), (1, LOOSE, 5)))
def test_a_replay_equals_the_walk_it_replays(probe, branch, tol, pieces):
    expected = _call(probe, _reference, _data(branch), tol, pieces)
    with walk._arrangement_band_scope() as store:
        first = _call(probe, walk._prove_branch_band, _data(branch), tol, pieces)
        second = _call(probe, walk._prove_branch_band, _data(branch), tol, pieces)
        stored = len(store.traces)
    assert first.outcome is None if expected.outcome is None else first.outcome[:3] == expected.outcome[:3]
    assert second.outcome is None if expected.outcome is None else second.outcome[:3] == expected.outcome[:3]
    assert first.polls == second.polls == expected.polls
    assert stored == (expected.outcome is None)         # a refusal is never kept
    assert (second.abc == 0) == (expected.outcome is None)


def test_nothing_is_reused_outside_an_attempt(probe):
    first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    second = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert first.abc == second.abc > 0
    assert walk._active_band_walks() is None


def _changed():
    """Inputs of the stored walk (``LOOSE``, 16 pieces) that differ in one respect each."""
    yield "tolerance", dict(tol=F(11, 100))
    yield "plane offset", dict(offset=F(934, 1000))
    yield "branch", dict(data=_data(-1))
    yield "start", dict(data=_data(start=F(-2, 5)))
    yield "sweep", dict(data=_data(sweep=F(9, 10)))
    yield "second support", dict(data=_data(radius_squared=F(101, 100)))
    yield "pieces", dict(pieces=8)


@pytest.mark.parametrize("name", [name for name, _ in _changed()])
def test_distinct_inputs_are_not_reused(probe, name):
    def options():          # fresh data objects for every proof
        return {"tol": LOOSE, "pieces": 16, **dict(_changed())[name]}
    expected = _call(probe, _reference, **options())
    options = options()
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        actual = _call(probe, walk._prove_branch_band, **options)
    assert actual.abc > 0
    assert actual.outcome is None if expected.outcome is None else actual.outcome[:3] == expected.outcome[:3]
    assert actual.polls == expected.polls


@pytest.mark.parametrize("name,value", (("BAND_DEPTH", 11), ("BAND_BOXES", 4000), ("L_MAX", 3)))
def test_a_changed_module_setting_is_not_reused(probe, name, value):
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        with _setting(walk, name, value):
            expected = _call(probe, _reference, _data(), LOOSE, 16)
            actual = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert actual.abc > 0
    _same(actual, expected)


@pytest.mark.parametrize("name,value", (("_MAX_OPERATIONS", 150_000), ("_BASE_BITS", 70), ("_LEVEL_BITS", 16)))
def test_a_changed_predicate_limit_is_not_reused(probe, name, value):
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        with _setting(exact_predicates, name, value):
            expected = _call(probe, _reference, _data(), LOOSE, 16)
            actual = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert actual.abc > 0
    _same(actual, expected)


def test_mutated_caller_data_is_not_reused(probe):
    """Equal content is reused, never the object: a list the caller changed in place is a different input."""
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        moved = _data()
        moved.power[1] = (F(0), F(21, 20), F(0))
        expected = _call(probe, _reference, copy_of(moved), LOOSE, 16)
        actual = _call(probe, walk._prove_branch_band, moved, LOOSE, 16)
    assert actual.abc > 0
    _same(actual, expected)


def copy_of(data):
    other = walk.copy(data)
    other.power = [tuple(vector) for vector in data.power]
    return other


@pytest.mark.parametrize("flip", (("_MAX_OPERATIONS", 1, exact_predicates), ("_BASE_BITS", 60, exact_predicates),
                                  ("L_MAX", 3, walk), ("BAND_BOXES", 40, walk)))
def test_a_setting_changed_at_a_poll_falls_back_to_the_computation(probe, monkeypatch, flip):
    """A callback that changes a setting at a poll of the replay: from there the proof computes as the original does
    under the change (no stale success)."""
    name, value, module = flip
    monkeypatch.setattr(walk, "BAND_BOXES", 30 if name != "BAND_BOXES" else 4096)
    with walk._arrangement_band_scope() as store:
        first = _call(probe, walk._prove_branch_band, _data(), TIGHT, 1)
        recorded = len(store.traces)
        change = _Flip(module, name, value)
        try:
            actual = _call(probe, walk._prove_branch_band, _data(), TIGHT, 1, hook=change)
        finally:
            change.restore()
        change = _Flip(module, name, value)
        try:
            expected = _call(probe, _reference, _data(), TIGHT, 1, hook=change)
        finally:
            change.restore()
        assert len(store.traces) == recorded            # a walk run under a changing setting is not kept
    assert (actual.outcome is None if expected.outcome is None else actual.outcome[:3] == expected.outcome[:3])
    assert actual.polls == expected.polls
    assert actual.ops == expected.ops                   # the change comes before any step: the same steps follow
    if first.outcome is None and name == "_MAX_OPERATIONS":
        assert expected.outcome is not None             # the stale record would have said "proved"


def test_data_mutated_at_a_poll_falls_back(probe):
    def mutate(poll, data):
        if poll == 2:
            data.power[1] = (F(0), F(21, 20), F(0))
    with walk._arrangement_band_scope() as store:
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        expected = _call(probe, _reference, _data(), LOOSE, 16, hook=mutate)
        actual = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, hook=mutate)
        assert len(store.traces) == 1
    assert actual.abc > 0
    assert actual.outcome is None if expected.outcome is None else actual.outcome[:3] == expected.outcome[:3]
    assert actual.polls == expected.polls


def test_box_budget_refusal_is_not_cached_and_not_bypassed(probe, monkeypatch):
    with walk._arrangement_band_scope() as store:
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)             # recorded under 4096 boxes
        monkeypatch.setattr(walk, "BAND_BOXES", 4)
        expected = _call(probe, _reference, _data(), LOOSE, 16)
        refused = [_call(probe, walk._prove_branch_band, _data(), LOOSE, 16) for _ in range(2)]
        assert len(store.traces) == 1                                           # the refusals added nothing
        monkeypatch.setattr(walk, "BAND_BOXES", 4096)
        again = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert expected.outcome is not None and "box budget" in expected.outcome[2]
    for result in refused:
        assert result.outcome[:3] == expected.outcome[:3] and result.polls == expected.polls and result.abc > 0
    assert again.outcome is None and again.abc == 0                             # the original record is still good


def test_cancellation_escapes_with_its_identity_at_every_poll(probe):
    total = _call(probe, _reference, _data(), LOOSE, 16).polls
    for stop_at in range(1, total+1):
        error = _Stop(stop_at)
        with walk._arrangement_band_scope() as store:
            cancelled = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, stop_at=stop_at, error=error)
            assert cancelled.outcome[3] is error and cancelled.polls == stop_at
            assert not store.traces                                             # a cancelled walk is not kept
            _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
            error = _Stop(stop_at)
            replay = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, stop_at=stop_at, error=error)
            assert replay.outcome[3] is error and replay.polls == stop_at
            assert len(store.traces) == 1
        reference = _call(probe, _reference, _data(), LOOSE, 16, stop_at=stop_at, error=error)
        assert reference.outcome[3] is error and reference.polls == stop_at


def test_a_callers_refusal_escapes_unchanged_from_a_replay(probe):
    total = _call(probe, _reference, _data(), LOOSE, 16).polls
    error = walk.R4MemberSupportRefusal("the caller's own refusal")
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        replay = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, stop_at=total, error=error)
    assert replay.outcome[3] is error and replay.polls == total and replay.abc == 0


def test_both_contexts_must_be_off(probe, monkeypatch):
    monkeypatch.setattr(walk, "r4_contexts", lambda: (True, False))
    with walk._arrangement_band_scope() as store:
        first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        second = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
    assert first.abc == second.abc > 0 and not store.traces


def test_the_store_is_bounded(probe):
    with walk._arrangement_band_scope() as store:
        for number in range(walk._BAND_WALKS_LIMIT+3):
            _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, offset=OFFSET+F(number, 100000))
        assert len(store.traces) == walk._BAND_WALKS_LIMIT


# ------------------------------------------------------------------------------------------------ lifetime

def test_the_frozen_content_is_lossless_and_immutable():
    mutable = [F(1, 3), 0.5, 2, True, None, (F(0), [F(1)])]
    frozen = walk._frozen_exact(mutable)
    mutable[0] = F(1, 2)
    mutable[5][1][0] = F(7)
    assert frozen == walk._frozen_exact([F(1, 3), 0.5, 2, True, None, (F(0), [F(1)])])
    hash(frozen)
    assert len({walk._frozen_exact(v) for v in (1, F(1), 1.0, True)}) == 4          # kinds are not conflated
    assert walk._frozen_exact(F(1, 3)) != walk._frozen_exact(F(1, 3)+F(1, 2**200))
    for refused in (float("nan"), float("inf"), "1", object(), {1: 2}):
        with pytest.raises(TypeError):
            walk._frozen_exact(refused)


def test_reentry_and_nesting_have_their_own_stores(probe):
    with walk._arrangement_band_scope() as outer:
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        with walk._arrangement_band_scope() as inner:
            assert walk._active_band_walks() is inner is not outer
            nested = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
            assert nested.abc > 0 and len(inner.traces) == 1
        assert walk._active_band_walks() is outer
        assert _call(probe, walk._prove_branch_band, _data(), LOOSE, 16).abc == 0
    assert inner.finished and outer.finished and not outer.traces and not inner.traces
    assert walk._active_band_walks() is None
    with walk._arrangement_band_scope():
        assert _call(probe, walk._prove_branch_band, _data(), LOOSE, 16).abc > 0    # nothing survives the attempt


def test_an_exception_ends_the_attempt(probe):
    with pytest.raises(_Stop):
        with walk._arrangement_band_scope() as store:
            _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
            raise _Stop()
    assert store.finished and not store.traces and walk._active_band_walks() is None


def test_a_context_copied_during_the_attempt_keeps_nothing_after_it(probe):
    with walk._arrangement_band_scope():
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        copied = contextvars.copy_context()
        inside = copied.run(lambda: _call(probe, walk._prove_branch_band, _data(), LOOSE, 16))
        assert inside.abc == 0
    late = copied.run(lambda: _call(probe, walk._prove_branch_band, _data(), LOOSE, 16))
    assert late.abc > 0 and copied.run(walk._active_band_walks) is None


def test_a_callback_runs_outside_the_attempt():
    seen = []
    callback = walk.outside_solve(lambda: seen.append(walk._active_band_walks()))
    with walk._arrangement_band_scope() as store:
        callback()
        assert walk._active_band_walks() is store
        walk.outside_solve(callback)()
    assert seen == [None, None] and walk.outside_solve(None) is None


# ------------------------------------------------------------------------------------------------ the entry point

def _domain():
    from test_r4_rectangular_cylinder import _rectangle
    return _rectangle(.3, 1., 2., 3.)


def _observe(monkeypatch, *actions):
    """Replace ``_arrange_material_once`` (the unit of one scope): call ``n`` logs the live store and its options, then
    runs ``actions[n]`` (the last one repeats) on the options and returns its result."""
    calls = []

    def once(domain, traces, **options):
        calls.append(SimpleNamespace(store=walk._active_band_walks(), options=options))
        return actions[min(len(calls), len(actions))-1](options)
    monkeypatch.setattr(material_arrangement, "_arrange_material_once", once)
    return calls


def _arrange(**options):
    return material_arrangement.arrange_material(_domain(), (), tolerance=1e-3, **options)


def _refuse(message, seams=0):
    def refuse(options):
        options["record"]["seams"] = seams
        raise material_arrangement.GeometryError(message)
    return refuse


def test_each_arrangement_attempt_has_its_own_scope(probe, monkeypatch):
    """One ``_arrange_material_once`` call is the scope: its two proofs share (the second forms no enclosure), the
    next call does not see them, its callback runs outside the store and an explicit budget keeps none."""
    results, seen = [], []

    def attempt(options):
        callback = options["cancellation_check"]
        if callback is not None:
            callback()
        first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        second = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        results.append((first.abc, second.abc))
        return "cells"
    calls = _observe(monkeypatch, attempt)
    assert _arrange(cancellation_check=lambda: seen.append(walk._active_band_walks())) == "cells"
    assert _arrange() == "cells"
    assert _arrange(max_predicates=10**6) == "cells"
    one, two, budgeted = calls
    assert one.store is not None and two.store is not None and one.store is not two.store
    assert one.store.finished and two.store.finished
    (first, second), (again, repeated), (plain, plain_again) = results
    assert first > 0 and second == 0 and again > 0 and repeated == 0
    assert budgeted.store is None and plain == plain_again > 0 and budgeted.options["max_predicates"] == 10**6
    assert seen == [None]                                       # the callback saw no store
    assert walk._active_band_walks() is None


def test_a_declined_ring_split_and_its_baseline_repeat_have_scopes_of_their_own(monkeypatch):
    """The ring_split attempt declines (no ``record["ring_split"]``), the chain repeats the baseline attempt: two
    ``_arrange_material_once`` calls, two live scopes, neither feeding the other."""
    calls = _observe(monkeypatch, _refuse("declined"), lambda options: "cells")
    assert _arrange(seam_policy="ring_split") == "cells"
    ring, baseline = calls
    assert ring.options["seam_policy"] == "ring_split" and "seam_policy" not in baseline.options
    assert ring.store is not None and baseline.store is not None and ring.store is not baseline.store
    assert ring.store.finished and baseline.store.finished and walk._active_band_walks() is None


def test_a_seam_rotation_retry_has_a_scope_of_its_own(monkeypatch):
    calls = _observe(monkeypatch, _refuse(material_arrangement._UNRESOLVED_BRIDGE, seams=1), lambda options: "cells")
    assert _arrange() == "cells"
    first, retry = calls
    assert "seam_rotation" not in first.options and retry.options["seam_rotation"] == material_arrangement._SEAM_RETRY_ROTATION
    assert first.store is not None and retry.store is not None and first.store is not retry.store
    assert first.store.finished and retry.store.finished and walk._active_band_walks() is None


def test_a_nested_budgeted_call_masks_the_store_and_restores_it(monkeypatch):
    after = []

    def outer(options):
        _arrange(max_predicates=10**6)              # a nested call with an explicit budget ...
        after.append(walk._active_band_walks())     # ... leaves this attempt's store as it was
        _arrange()                                  # a nested call without one has a store of its own
        after.append(walk._active_band_walks())
        return "cells"
    calls = _observe(monkeypatch, outer, lambda options: "cells")
    assert _arrange() == "cells"
    top, budgeted, plain = calls
    assert top.store is not None and budgeted.store is None            # masked, not the parent's
    assert plain.store is not None and plain.store is not top.store and plain.store.finished
    assert after == [top.store, top.store] and top.store.finished and walk._active_band_walks() is None


def test_an_attempt_that_fails_ends_its_scope(monkeypatch):
    calls = _observe(monkeypatch, _refuse("refused"))
    with pytest.raises(material_arrangement.GeometryError):
        _arrange()
    assert calls and all(call.store is not None and call.store.finished for call in calls)
    assert walk._active_band_walks() is None


def test_the_callback_of_a_real_arrangement_keeps_the_callers_solve_state_and_its_error():
    """No stand-in: the first poll of the real arrangement sees the caller's solve snapshot (not the live state, as
    under ``outside_solve``) but no store, and the exception instance it raises is the one that escapes."""
    stop, seen = _Stop("the caller's own"), []

    def check():
        seen.append((tuple(walk.r4_contexts()), walk._active_band_walks()))
        raise stop
    with walk.solve_contexts((True, False)):
        assert tuple(walk.live_r4_contexts()) == (False, False)
        with pytest.raises(_Stop) as caught:
            _arrange(cancellation_check=check)
    assert caught.value is stop and seen[0] == ((True, False), None)
    assert walk._active_band_walks() is None


# ------------------------------------------------------------------------------------------------ the scope helpers

def test_the_budgeted_scope_masks_its_parent_and_restores_it():
    with walk._arrangement_band_scope() as outer:
        with walk._arrangement_band_scope(False) as masked:
            assert masked is None and walk._active_band_walks() is None
        assert walk._active_band_walks() is outer
        with pytest.raises(_Stop):
            with walk._arrangement_band_scope(False):
                raise _Stop()
        assert walk._active_band_walks() is outer
        with walk._arrangement_band_scope(True) as fresh:
            assert fresh is not outer and walk._active_band_walks() is fresh
        assert fresh.finished and not fresh.traces and not fresh.pins and walk._active_band_walks() is outer
    assert walk._active_band_walks() is None


def test_a_closed_store_is_never_active_even_through_a_copied_reference():
    with walk._arrangement_band_scope() as store:
        copied = contextvars.copy_context()
        assert copied.run(walk._active_band_walks) is store
    assert copied.run(walk._active_band_walks) is None                  # the copy still refers to it
    assert contextvars.copy_context().run(lambda: (walk._BAND_WALKS.set(store), walk._active_band_walks())[1]) is None


def test_the_band_hider_hides_only_the_store_and_keeps_reentry_and_identity():
    seen, error = [], _Stop("identity")

    def callback(*args, **kwargs):
        seen.append((tuple(walk.r4_contexts()), walk._active_band_walks()))
        if args == ("raise",):
            raise error
        with walk._arrangement_band_scope() as own:           # a query of the callback's own: a scope of its own
            assert walk._active_band_walks() is own
            assert walk._outside_band_walks(lambda: walk._active_band_walks())() is None
        return args, kwargs
    hidden, contract = walk._outside_band_walks(callback), walk.outside_solve(callback)
    assert walk._outside_band_walks(None) is None
    with walk.solve_contexts((True, False)):
        with walk._arrangement_band_scope() as store:
            assert hidden(1, a=2) == ((1,), {"a": 2}) and walk._active_band_walks() is store
            with pytest.raises(_Stop) as caught:
                hidden("raise")
            assert caught.value is error and walk._active_band_walks() is store
            assert contract(3) == ((3,), {})                # outside_solve's contract: no snapshot, no store either
    assert seen == [((True, False), None)]*2 + [((False, False), None)]


# ------------------------------------------------------------------------------------------------ cache suitability

def test_the_key_holds_no_caller_object_so_no_caller_equality_or_hash_runs(probe, monkeypatch):
    class Hostile:
        def __init__(self, function):
            self.function = function

        def __eq__(self, other):
            raise AssertionError("a caller's equality ran")

        def __hash__(self):
            raise AssertionError("a caller's hash ran")

        def __call__(self, *args):
            return self.function(*args)
    monkeypatch.setattr(walk, "_form_value", Hostile(walk._form_value))
    with walk._arrangement_band_scope() as store:
        first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        second = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        assert len(store.traces) == 1 and len(store.pins) == 1
    assert first.outcome is None and second.outcome is None and first.abc > 0 and second.abc == 0


def test_a_proof_function_replaced_at_a_poll_is_not_replayed(probe):
    original = walk._form_value
    with walk._arrangement_band_scope() as store:
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        change = _Flip(walk, "_form_value", lambda engine, form, y: original(engine, form, y))
        try:
            actual = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, hook=change)
        finally:
            change.restore()
        assert len(store.traces) == 1                           # a walk run under a changing function is not kept
    assert actual.abc > 0 and actual.outcome is None


def test_a_walk_whose_scope_closes_mid_proof_computes_from_there(probe):
    with walk._arrangement_band_scope() as store:
        _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)

        def close(poll, data):
            if poll == 2:
                store.finished = True
        actual = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, hook=close)
    expected = _call(probe, _reference, _data(), LOOSE, 16)
    assert actual.abc > 0 and actual.polls == expected.polls and actual.outcome is None


def test_a_failed_suitability_test_shares_nothing_and_makes_no_engine(monkeypatch):
    _, form = _plane()                  # (no ``probe``: its patches must stay out of the ``undo`` below)
    with walk._arrangement_band_scope():
        assert walk._band_walk(_data(), form, F(1), None, 16) is not None
        made = []

        class Counting(Canonical):
            def __init__(self, level):
                made.append(level)
                super().__init__(level)
        monkeypatch.setattr(exact_predicates, "Canonical", Counting)
        assert walk._band_walk(_data(), form, F(1), None, 16) is None
        assert made == []                                       # the admission read identities, it made no engine
        monkeypatch.undo()
        monkeypatch.setattr(exact_predicates, "_MAX_OPERATIONS", 2.5e5)
        assert walk._band_walk(_data(), form, F(1), None, 16) is None       # a non-int limit is no shared walk


def test_a_replaced_primitive_prevents_recording_and_stops_a_replay(probe, monkeypatch):
    original = Canonical.add
    calls = []

    def tracked(engine, left, right):
        calls.append(engine.level)
        return original(engine, left, right)

    with walk._arrangement_band_scope() as store:
        with monkeypatch.context() as patch:
            patch.setattr(Canonical, "add", tracked)
            uncached = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
            assert uncached.outcome is None and calls and not store.traces
        first = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16)
        assert first.outcome is None and len(store.traces) == 1
        calls.clear()
        change = _Flip(Canonical, "add", tracked)
        try:
            changed = _call(probe, walk._prove_branch_band, _data(), LOOSE, 16, hook=change)
        finally:
            change.restore()
        assert changed.outcome is None and changed.polls == first.polls
        assert calls and changed.abc > 0 and len(store.traces) == 1
