"""The elliptic stations of the first default full-turn walk are kept in its setup proof and replayed by later fresh walks.

``AngularLoop._classify`` of a fresh full-turn loop (default route, no poll, not projected) walks the loop's clearance
stations.  The seam ``EllipticArc`` stations of that FIRST walk that ``_Span.uv_rho`` completed afresh are frozen, at most
``al._ARC_RECORDS`` of them (``al._ARC_PER_SPAN`` per span position), as immutable pairs in the ``arcs`` field of the
``_SetupProof`` the walk's own setup kept: a field of their own, independent of the line ``stations``.  A later fresh
walk that replays that setup indexes them in a map of its own and, for a record of the same span position, ``t`` box,
``radial`` flag, engine state (``pi`` included), chart copy, seam reference and ``rho terms`` pre-state, charges the
recorded operations through ``_replay_charges`` (only if they fit) and enters the memo entries (also those of a reversed
arc's bound copy) and the lift slot as the call would have.  Whatever else happens (a miss, a hook, a poll, a budget that
does not fit), the original call runs.  The answer, the operations at every boundary and clearance test and every
refusal must be the cold walk's.

The fixtures are those of ``test_r4_elliptic_domain_reuse``.  Work is observed from outside with a profile hook, never by
replacing a guarded name of the production module before a walk.  "Evaluations" are the actual ``_Span._uv_rho`` calls
(memo hits make none); the baseline of an elliptic walk is the same walk with the proof's ``arcs`` removed (its setup and
its line stations replayed all the same).
"""

import dataclasses
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from anygeometry import exact_predicates as ep
from anygeometry import r4_angular_loop as al

try:
    from tests import test_r4_elliptic_domain_reuse as base
except ImportError:                      # ``tests`` is not a package: its directory is on the path
    import test_r4_elliptic_domain_reuse as base

native_classes = base.native_classes     # the autouse fixture of the shared fixtures
walk_only = base.walk_only               # and the one that sends every query to the walk
_UV_RHO = vars(al._Span)["_uv_rho"].__code__
_ARC = al._arc_uv_rho.__code__
_KEEP = vars(al.AngularLoop)["_setup_keep"].__code__


def _counted(action):
    """``(result, evaluations)`` of ``action()``, each evaluation as ``(span kind, t, radial)``."""
    calls = []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is _UV_RHO:
            held = frame.f_locals
            calls.append((held["self"].kind, held["t"], held["radial"]))

    sys.setprofile(hook)
    try:
        result = action()
    finally:
        sys.setprofile(previous)
    return result, calls


def _measure(model, face, point, observer):
    return _counted(lambda: base._run(model, face, point, observer))


def _arcs(calls):
    return [call for call in calls if call[0] == "ellipse"]


def _others(calls):
    return [call for call in calls if call[0] != "ellipse"]


def _cold(point, observer, **shape):
    model, face = base._model(**shape)
    return _measure(model, face, point, observer)


def _primed(observer, point=None, **shape):
    """``(model, face, proof, result, evaluations)`` of one cold projection, which keeps its proof."""
    model, face = base._model(**shape)
    point = base._points()[0] if point is None else point
    result, calls = _measure(model, face, point, observer)
    proof = base._proof(model)
    assert isinstance(proof, al._SetupProof)
    return model, face, proof, result, calls


def _slot(model):
    return model._material_domain_cache[base.SLOT][3]


def _walk(model, face, point, observer, **fields):
    """The walk of ``point`` with ``fields`` of the proof replaced (its setup is replayed all the same); the proof is back
    afterwards."""
    slot = _slot(model)
    proof = slot[0]
    slot[0] = dataclasses.replace(proof, **fields)
    try:
        return _measure(model, face, point, observer)
    finally:
        slot[0] = proof


def _bound(model, face):
    domain = model._material_domain(face)
    bound = al.AngularLoop.bind(domain._stored_angular_chart(), domain.boundaries[0])
    if domain._angular_setup_proof is not None:
        al.attach_setup_slot(bound, domain._angular_setup_proof, 0)
    return bound


def test_the_first_walk_keeps_bounded_immutable_elliptic_records_apart_from_the_line_stations(monkeypatch):
    observer = base._observe(monkeypatch)
    model, face, proof, _, calls = _primed(observer)
    arcs = proof.arcs
    assert type(arcs) is tuple and 1 <= len(arcs) <= al._ARC_RECORDS == 256
    assert al._frozen_value(arcs) and al._frozen_value(proof.key)
    ellipses = {index for index, span in enumerate(_bound(model, face).spans) if span.kind == "ellipse"}
    assert len(ellipses) >= 2
    keys = [key for key, _ in arcs]
    assert len(set(keys)) == len(keys)                       # one record per (span position, t, radial)
    assert all(type(pair) is tuple and len(pair) == 2 for pair in arcs)
    assert {key[0] for key in keys} <= ellipses              # only the elliptic spans are recorded
    assert all(type(key[1]) is al.Fraction and type(key[2]) is al.Fraction and type(key[3]) is bool for key in keys)
    assert all(keys.count(key) == 1 and sum(other[0] == key[0] for other in keys) <= al._ARC_PER_SPAN for key in keys)
    assert len(arcs) <= len(_arcs(calls))                    # a record is a station the cold walk evaluated
    for _, record in arcs:
        assert len(record) == 9 and type(record[1]) is int and record[1] > 0       # the operations it charged
        assert type(record[2]) is int and len(record[6]) == 2
    # The line stations are the proof's other field: other positions, neither field read for the other.
    assert proof.stations and not {key[0] for key, _ in proof.stations} & {key[0] for key in keys}


def test_a_later_fresh_walk_replays_the_elliptic_records_with_the_cold_answer_and_operations(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    cold, cold_calls = _cold(point, observer)
    model, face, proof, first, first_calls = _primed(observer, point)
    assert first == cold and len(first_calls) == len(cold_calls)              # gathering changes nothing
    arcs = proof.arcs
    baseline, baseline_calls = _walk(model, face, point, observer, arcs=())
    assert baseline == cold and base._replayed(observer, proof)
    warm, warm_calls = _measure(model, face, point, observer)
    assert warm == cold                                      # bitwise answer, and the operations of every test
    assert base._replayed(observer, proof) and base._proof(model) is proof and proof.arcs is arcs
    saved = len(_arcs(baseline_calls)) - len(_arcs(warm_calls))
    assert 1 <= saved <= len(arcs)                           # observed reuse, never beyond the records
    assert len(baseline_calls) - len(warm_calls) == saved    # no other span's work changed
    assert _others(warm_calls) == _others(baseline_calls)
    assert all(call in _arcs(baseline_calls) for call in _arcs(warm_calls))   # nothing evaluated that was not before


def test_the_elliptic_records_and_the_line_stations_are_independent_fields(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    bare, bare_calls = _walk(model, face, point, observer, arcs=(), stations=())
    only_arcs, arcs_calls = _walk(model, face, point, observer, stations=())
    only_lines, lines_calls = _walk(model, face, point, observer, arcs=())
    both, both_calls = _measure(model, face, point, observer)
    assert bare == only_arcs == only_lines == both == reference
    assert len(_arcs(arcs_calls)) < len(_arcs(bare_calls)) and _others(arcs_calls) == _others(bare_calls)
    assert len(_others(lines_calls)) < len(_others(bare_calls)) and _arcs(lines_calls) == _arcs(bare_calls)
    assert _arcs(both_calls) == _arcs(arcs_calls) and _others(both_calls) == _others(lines_calls)
    assert base._proof(model) is proof


def test_other_points_replay_the_records_they_share_and_walk_the_rest_cold(monkeypatch):
    observer = base._observe(monkeypatch)
    cold = [_cold(point, observer)[0] for point in base._points()]
    model, face, proof, first, _ = _primed(observer)
    assert first == cold[0]
    saved = []
    for point, reference in zip(base._points(), cold):
        _, baseline_calls = _walk(model, face, point, observer, arcs=())
        result, calls = _measure(model, face, point, observer)
        assert result == reference
        assert base._proof(model) is proof                   # the proof, its records included, is never replaced
        saved.append(len(_arcs(baseline_calls)) - len(_arcs(calls)))
        assert len(baseline_calls) - len(calls) == saved[-1]
    assert all(0 <= count <= len(proof.arcs) for count in saved) and saved[0] >= 1


@pytest.mark.parametrize("tamper", ["engine state", "radial flag", "other position", "copy", "reference", "rho terms",
                                    "operations"])
def test_a_record_that_does_not_match_is_a_miss_and_the_walk_is_cold(monkeypatch, tamper):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    _, baseline_calls = _walk(model, face, point, observer, arcs=())
    pairs = []
    for key, record in proof.arcs:
        if tamper == "engine state":
            record = (("other",), *record[1:])
        elif tamper == "radial flag":
            key = (*key[:3], not key[3])        # the walk never asks one t with both flags: no key is asked for
        elif tamper == "other position":
            key = (-1, *key[1:])
        elif tamper == "copy":
            record = (*record[:2], record[2] + 1, *record[3:])
        elif tamper == "reference":
            record = (*record[:3], ("other",), *record[4:])
        elif tamper == "rho terms":
            record = (*record[:6], (not record[6][0], record[6][1]), *record[7:])
        else:
            record = (record[0], None, *record[2:])              # not an operation count
        pairs.append((key, record))
    tampered = dataclasses.replace(proof, arcs=tuple(pairs))
    _slot(model)[0] = tampered
    warm, calls = _measure(model, face, point, observer)
    assert warm == reference
    assert len(calls) == len(baseline_calls)                 # no elliptic station was replayed, the line stations were
    assert _arcs(calls) == _arcs(baseline_calls)
    assert base._replayed(observer, tampered)                # the setup itself still is


def test_an_elliptic_cap_bounds_what_is_kept(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    monkeypatch.setattr(al, "_ARC_RECORDS", 2)
    model, face, proof, first, _ = _primed(observer, point)
    assert len(proof.arcs) == 2 and first == reference
    warm, _ = _measure(model, face, point, observer)
    assert warm == reference and base._proof(model) is proof and len(proof.arcs) == 2


def test_a_cap_per_span_keeps_room_for_every_span(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    monkeypatch.setattr(al, "_ARC_PER_SPAN", 1)
    model, face, proof, first, _ = _primed(observer, point)
    positions = [key[0] for key, _ in proof.arcs]
    assert first == reference and 1 <= len(positions) == len(set(positions))      # at most one record per span position
    assert _measure(model, face, point, observer)[0] == reference


def test_arc_entries_are_the_calls_own_new_memo_entries_and_nothing_else():
    entry = al._arc_entries
    tail = (("points", 1), ("uv_rho", 1))
    items = ((("points", 1), "a"), (("uv_rho", 1), "b"))
    terms = ("rho terms", "c")
    assert entry(items, tail, False) and entry(items, tail, True)
    assert entry((terms, *items), tail, False)                # ``rho terms`` the memo lacked
    assert not entry((terms, *items), tail, True)             # ... but it held them: not this call's entry
    assert not entry((("other", 0), *items), tail, False)     # no other leading entry
    assert not entry((terms, terms, *items), tail, False)     # at most one
    assert not entry(items[:1], tail, False) and not entry((), tail, False)
    assert not entry((items[1], items[0]), tail, False)       # in the call's order
    assert not entry(((("points", 2), "a"), items[1]), tail, False)
    assert entry((), (), True) and not entry(items, (), False)


@pytest.mark.parametrize("name", ["_arc_uv_rho", "_arc_entries", "_ArcLedger", "_station_uv_rho", "_StationLedger",
                                  "_held_lift", "_native_lift_route", "_native_key_hashing", "_plain_reference",
                                  "_bits_equal", "_frozen_value"])
def test_a_replaced_elliptic_dependency_disables_the_replay(monkeypatch, name):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = getattr(al, name)

    def counting(*args, **kwargs):
        return original(*args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(al, name, counting)
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)       # a wholly cold walk
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._setup_native()


def test_a_replaced_elliptic_loop_member_disables_the_replay(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = al.AngularLoop._arc_ledger

    def counting(self, *args, **kwargs):
        return original(self, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(al.AngularLoop, "_arc_ledger", counting)
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._setup_native()


@pytest.mark.parametrize("options", [dict(), dict(projected=True)])
def test_a_walk_with_a_poll_or_a_projected_walk_never_uses_the_records(monkeypatch, options):
    observer = base._observe(monkeypatch)
    uv = (0.12, 0.5)
    reference, reference_calls = _counted(lambda: base._direct(*base._model(), uv, **options))
    model, face = base._model()
    _, proof = base._prime(model, face, observer)
    assert proof.arcs
    walk, calls = _counted(lambda: base._direct(model, face, uv, **options))
    assert walk == reference                                 # verdict and polls
    assert len(calls) == len(reference_calls)                # as many evaluations as a never primed model's
    assert base._proof(model) is proof and proof.arcs


def test_a_walk_on_a_warm_loop_never_uses_the_records(monkeypatch):
    """Only the first walk of a freshly bound loop replays: the second walk of the same loop is that of a loop that
    was walked cold first."""
    observer = base._observe(monkeypatch)
    model, face, proof, _, _ = _primed(observer)
    reference_model, reference_face = base._model()
    length = model.tolerance.length
    results = []
    for owner, owner_face in ((model, face), (reference_model, reference_face)):
        bound = _bound(owner, owner_face)
        run = []
        for uv in ((0.12, 0.5), (0.31, 0.45), (0.12, 0.5)):
            try:
                found, calls = _counted(lambda: bound.classify(uv, length))
            except Exception as error:
                found, calls = ("refused", type(error).__name__, str(error)), []
            run.append((found, len(calls)))
        results.append(run)
    assert [item for item in results[0][1:]] == [item for item in results[1][1:]]     # the warm walks, as ever
    assert [item[0] for item in results[0]] == [item[0] for item in results[1]]
    assert base._proof(model) is proof


@pytest.mark.parametrize("extra", [5, 100, 3000, 60000])
def test_a_tight_operation_limit_falls_where_the_cold_walk_does(monkeypatch, extra):
    observer = base._observe(monkeypatch)
    model, face, proof, entry = base._setup_budgets(monkeypatch, observer)
    point = base._points()[0]
    reference_model, reference_face = base._model()           # built before the budget is tightened
    with monkeypatch.context() as scope:
        scope.setattr(ep, "_MAX_OPERATIONS", entry + extra)
        reference = base._run(reference_model, reference_face, point, observer)
        assert base._run(model, face, point, observer) == reference      # a refusal falls at the same operation
        assert base._run(model, face, point, observer) == reference


def test_a_low_renewal_cutoff_is_that_of_the_cold_walk(monkeypatch):
    observer = base._observe(monkeypatch)
    model, face, proof, entry = base._setup_budgets(monkeypatch, observer)
    point = base._points()[0]
    for cutoff in (entry + 1, entry + 400, entry + 4000):
        reference_model, reference_face = base._model()
        with monkeypatch.context() as scope:
            scope.setattr(al, "_RENEW_OPERATIONS", cutoff)
            reference = base._run(reference_model, reference_face, point, observer)
            assert base._run(model, face, point, observer) == reference
            assert base._run(model, face, point, observer) == reference


def test_a_stored_field_changed_in_place_is_not_answered_from_the_records(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[1]
    model, face, proof, _, _ = _primed(observer, point)
    base._bumped_sweep(model, face)
    reference_model, reference_face = base._model()
    base._bumped_sweep(reference_model, reference_face)
    reference, reference_calls = _measure(reference_model, reference_face, point, observer)
    result, calls = _measure(model, face, point, observer)
    assert result == reference and len(calls) == len(reference_calls)
    assert not base._replayed(observer, proof)


@pytest.mark.parametrize("shape", [dict(bottom=2), dict(bottom=2, top=2)])
def test_more_elliptic_edges_replay_with_the_cold_answer(monkeypatch, shape):
    observer = base._observe(monkeypatch)
    points = base._points()
    cold = [_cold(point, observer, **shape)[0] for point in points]
    model, face, proof, first, _ = _primed(observer, **shape)
    assert first == cold[0] and proof.arcs
    for point, reference in zip(points, cold):
        assert _measure(model, face, point, observer)[0] == reference
    assert base._proof(model) is proof


def test_a_second_reader_of_the_loop_keeps_no_records(monkeypatch):
    """A second engine reading the bound loop while the first walk gathers: nothing is kept (``_sole_reader``)."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face = base._model()
    seen = []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is _ARC and not seen:
            seen.append(frame.f_back.f_locals["self"]._sole_reader(al.Canonical(1)))

    sys.setprofile(hook)
    try:
        result, _ = _measure(model, face, point, observer)
    finally:
        sys.setprofile(previous)
    assert seen and result == reference
    proof = base._proof(model)
    assert isinstance(proof, al._SetupProof) and proof.arcs == () and proof.stations == ()
    assert _measure(model, face, point, observer)[0] == reference            # and the next walk is the cold one again


def test_the_reader_mark_is_tested_after_the_validation_that_precedes_the_publication(monkeypatch):
    """``_frozen_value`` runs in ``_setup_keep`` before the publication: a second reader entering there is seen."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face = base._model()
    native, seen, installed = al._frozen_value, [], []

    def validating(value):
        caller = sys._getframe(1)
        if caller.f_code is _KEEP and not seen:
            seen.append(caller.f_locals["self"]._sole_reader(al.Canonical(1)))
        return native(value)

    previous = sys.getprofile()

    def hook(frame, event, arg):                        # installed once the walk's ledgers are made (they read the helpers)
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is _ARC and not installed:
            installed.append(True)
            monkeypatch.setattr(al, "_frozen_value", validating)

    sys.setprofile(hook)
    try:
        result, _ = _measure(model, face, point, observer)
    finally:
        sys.setprofile(previous)
        monkeypatch.setattr(al, "_frozen_value", native)
    assert installed and seen and result == reference
    proof = base._proof(model)
    assert isinstance(proof, al._SetupProof) and proof.arcs == () and proof.stations == ()


def test_threads_sharing_a_primed_model_match_cold_walks():
    """No lock and no shared mutable record: a reader's map is its own, a racing proof replacement only recomputes."""
    model, face = base._model()
    points = base._points()
    reference = [base._outcome(*base._model(), point) for point in points]
    base._outcome(model, face, points[0])                    # prime
    assert base._proof(model).arcs
    readers = 2
    barrier = Barrier(readers, timeout=30)

    def read(index):
        barrier.wait()
        return [base._outcome(model, face, points[(index + step) % len(points)]) for step in range(len(points))]

    with ThreadPoolExecutor(readers) as pool:
        found = list(pool.map(read, range(readers)))
    for index, outcomes in enumerate(found):
        assert outcomes == [reference[(index + step) % len(points)] for step in range(len(points))]


# ------------------------------------------------------------------------------------------------ the integer route
# ``_Span._ellipse`` forms its enclosure and the box under the radii's square root on integers (``_ellipse_point``,
# ``_ellipse_radii``) when ``_native_ellipse`` holds. The reference is the original statements, which stay as the answer
# of every decline (here: the gate patched to False), and a copy of them below for the helpers on their own.

_F, _BOX = al.Fraction, al.Box
_CASES = (
    # (center, u, v, angle, sweep), t
    (((_F(0.3), _F(-1.25), _F(2.0)), (_F(1.5), _F(-0.25), _F(0.0)), (_F(-0.75), _F(2.0), _F(0.5)), _F(0.1), _F(1.2)),
     _BOX(_F(1, 8), _F(3, 8))),                                             # binary values
    (((_F(1, 3), _F(-2, 7), _F(5, 11)), (_F(2, 3), _F(-1, 5), _F(1, 7)), (_F(-3, 4), _F(1, 9), _F(0)), _F(1, 3),
      _F(-5, 7)), _BOX(_F(1, 3), _F(5, 9))),                                # non-dyadic values and parameter box
    (((_F(0.5), _F(0.25), _F(0)), (_F(1), _F(0), _F(0.5)), (_F(0), _F(1), _F(-1)), _F(0.1), _F(3)),
     _BOX(_F(0), _F(1))),                                                   # width 3/2: both clamps at +-1
    (((_F(0), _F(0), _F(1)), (_F(1), _F(0), _F(0)), (_F(0), _F(1), _F(0)), _F(-1, 2), _F(1)),
     _BOX(_F(0), _F(1))),                                                   # a circle about the axis, middle angle 0
    (((_F(1), _F(0), _F(0)), (_F(1), _F(0), _F(0)), (_F(0), _F(1), _F(0)), _F(31416, 10000), _F(1, 100)),
     _BOX(_F(0), _F(1))),                                                   # radii reach 0: the clamp to the int 0
    (((_F(0), _F(0), _F(0)), (_F(0), _F(0), _F(0)), (_F(0), _F(0), _F(0)), _F(1, 4), _F(1)),
     _BOX(_F(1, 3), _F(1, 3))),                                             # all zero, a point parameter
    (((_F(-3, 2), _F(1, 8), _F(7, 3)), (_F(-2), _F(1, 3), _F(0.1)), (_F(0.7), _F(-1, 6), _F(3)), _F(-2), _F(5, 4)),
     _BOX(_F(-1, 4), _F(1, 2))),                                            # parameter box off [0, 1], mixed signs
)


def _shape(value):
    """``value`` with every ``Box`` end tagged by its type (``0`` and ``Fraction(0)`` are equal but not the same end)."""
    if isinstance(value, al.Box):
        return "box", type(value.lo), value.lo, type(value.hi), value.hi
    return tuple(map(_shape, value)) if isinstance(value, tuple) else value


def _ellipse_run(case, level, monkeypatch, *, native=True, engine=None):
    coefficients, t = case
    span = al._Span(None, coefficients, "ellipse")
    engine = ep.Canonical(level) if engine is None else engine
    with monkeypatch.context() as patch:
        if not native:
            patch.setattr(al, "_native_ellipse", lambda engine: False)
        result = span._ellipse(engine, t)
    return _shape(result), engine.operations, dict(span._memo)


@pytest.mark.parametrize("level", (0, 2))
@pytest.mark.parametrize("case", range(len(_CASES)))
def test_the_integer_route_of_an_ellipse_span_equals_the_original_statements(monkeypatch, case, level):
    assert _ellipse_run(_CASES[case], level, monkeypatch) == _ellipse_run(_CASES[case], level, monkeypatch, native=False)


def test_the_integer_route_is_taken_for_plain_values_and_writes_the_same_memo(monkeypatch):
    answers = []
    for name in ("_ellipse_point", "_ellipse_radii"):
        def watch(*args, _original=getattr(al, name)):
            found = _original(*args)
            answers.append(found is not None)
            return found
        monkeypatch.setattr(al, name, watch)
    for case in _CASES:
        _, _, memo = _ellipse_run(case, 0, monkeypatch)
        assert set(memo) == {"rho terms"} and memo["rho terms"][0] == al._rho_terms(*case[0][:3])[0]
    assert len(answers) == 2 * len(_CASES) and all(answers)


def _rational(rng, limit):
    den = rng.choice((1, 2, 8, 3, 7, 10, 1 << 53, 1 << 80, 1 << 112))
    return _F(rng.randint(-limit * den, limit * den), den)


def _ordered_box(rng, limit):
    low, high = _rational(rng, limit), _rational(rng, limit)
    return _BOX(low, low) if rng.random() < 0.2 else _BOX(min(low, high), max(low, high))


def _original_point(engine, center, u, v, at, width):
    sine, cosine = (al.Box(max(-1, value.lo - width), min(1, value.hi + width)) for value in at)
    return tuple(al.interval._add(engine.box(c), al.interval._add(al.interval._scale(cosine, a),
                                                                  al.interval._scale(sine, b)))
                 for c, a, b in zip(center, u, v, strict=True))


def _original_radii(engine, terms, slope, width, at):
    s_m, c_m = at
    double = (al.interval._sub(al.interval._square(c_m), al.interval._square(s_m)),
              al.interval._scale(al.interval._product(s_m, c_m), 2))
    value = engine.box(terms[0])
    for k, trig in zip(terms[1:], (c_m, s_m, *double), strict=True):
        value = al.interval._add(value, al.interval._scale(trig, k))
    return al.Box(max(0, value.lo - slope * width), max(0, value.hi + slope * width))


def test_the_integer_helpers_equal_the_interval_statements_on_random_plain_values():
    rng = random.Random(20261222)
    engine = ep.Canonical(0)
    points = zeros = 0
    for _ in range(400):
        center, u, v = ((tuple(_rational(rng, 3) for _ in range(3)) for _ in range(3)))
        at = (_ordered_box(rng, 1), _ordered_box(rng, 1))
        width = abs(_rational(rng, 2))
        terms, slope = al._rho_terms(center, u, v)
        if rng.random() < 0.5:
            terms = tuple(_rational(rng, 4) for _ in range(5))
            slope = sum(abs(term) for term in terms)
        found = al._ellipse_point(center, u, v, at, width)
        if found is not None:                    # a decline (a reversed clamped box) is the original statements
            points += 1
            assert _shape(found) == _shape(_original_point(engine, center, u, v, at, width))
        found = al._ellipse_radii(terms, slope, width, at)
        assert _shape(found) == _shape(_original_radii(engine, terms, slope, width, at))
        zeros += found.lo == 0
    assert points > 200 and 0 < zeros < 400      # both clamp outcomes of ``max(0, ...)`` occur


def test_the_integer_helpers_decline_what_they_do_not_take():
    class Sub(_F):
        pass

    class SubBox(_BOX):
        pass

    center, u, v = (_F(1), _F(2), _F(3)), (_F(1, 2), _F(0), _F(1)), (_F(0), _F(1), _F(-1, 3))
    at, width = (_BOX(_F(-1, 4), _F(1, 4)), _BOX(_F(3, 4), _F(1))), _F(1, 8)
    terms, slope = al._rho_terms(center, u, v)
    assert al._ellipse_point(center, u, v, at, width) is not None
    assert al._ellipse_radii(terms, slope, width, at) is not None
    for bad in ((1.0, _F(2), _F(3)), (1, _F(2), _F(3)), [_F(1), _F(2), _F(3)], (_F(1), _F(2)),
                (Sub(1), _F(2), _F(3))):
        assert al._ellipse_point(bad, u, v, at, width) is None
        assert al._ellipse_point(center, bad, v, at, width) is None
        assert al._ellipse_point(center, u, bad, at, width) is None
    for bad in (0.125, 1, Sub(1, 8)):
        assert al._ellipse_point(center, u, v, at, bad) is None
        assert al._ellipse_radii(terms, slope, bad, at) is None
    for bad in ((_BOX(_F(1, 4), _F(-1, 4)), at[1]), (at[0], _BOX(0.5, 0.75)), (at[0], SubBox(_F(3, 4), _F(1))),
                (at[0], at[0], at[1]), at[:1], (_BOX(_F(3), _F(3)), at[1])):    # the last: the clamped box reverses
        assert al._ellipse_point(center, u, v, bad, width) is None
    for bad in (at[:1], (at[0], _BOX(0.5, 0.75)), (_BOX(_F(1, 4), _F(-1, 4)), at[1])):
        assert al._ellipse_radii(terms, slope, width, bad) is None
    for bad in ((*terms[:4], 0.5), terms[:4], list(terms), (*terms[:4], 1)):
        assert al._ellipse_radii(bad, slope, width, at) is None
    assert al._ellipse_radii(terms, 1.0, width, at) is None


def test_a_replaced_helper_or_hook_keeps_the_original_statements(monkeypatch):
    case = _CASES[1]
    reference = _ellipse_run(case, 0, monkeypatch, native=False)
    assert al._native_ellipse(ep.Canonical(0))
    calls = []
    for owner, name in ((al.interval, "_scale"), (al.interval, "_product"), (al.interval, "_square"),
                        (al.interval, "_add"), (al.interval, "_sub")):
        def count(*args, _original=getattr(owner, name), _name=name):
            calls.append(_name)
            return _original(*args)
        with monkeypatch.context() as patch:
            patch.setattr(owner, name, count)
            assert not al._native_ellipse(ep.Canonical(0))
            assert _ellipse_run(case, 0, monkeypatch) == reference
        assert name in calls
    boxes = []
    engine = ep.Canonical(0)
    engine.box = lambda value, hi=None: boxes.append(value) or ep.Canonical.box(engine, value, hi)
    assert not al._native_ellipse(engine)
    found = _ellipse_run(case, 0, monkeypatch, engine=engine)
    assert boxes and (found[0], found[2]) == (reference[0], reference[2])      # the hook is called; same enclosure

    class Engine(ep.Canonical):
        pass

    assert not al._native_ellipse(Engine(0))
    found = _ellipse_run(case, 0, monkeypatch, engine=Engine(0))
    assert (found[0], found[2]) == (reference[0], reference[2])
    with monkeypatch.context() as patch:
        patch.setattr(_F, "__pow__", lambda self, other: self)          # the square of a box reads ``Fraction.__pow__``
        assert not al._native_ellipse(ep.Canonical(0))
    assert al._native_ellipse(ep.Canonical(0))


# ----------------------------------------------------------------- hooks the original statements reach are not bypassed
# A hook is a delegating replacement: the answer stays the original's, and a call to it proves that the original statement
# ran (the integer route calls none of them).


def _delegating(monkeypatch, owner, name, calls, *, keep=lambda args: True):
    original = vars(owner)[name]

    def hook(*args):
        if keep(args):
            calls.append(args)
        return original(*args)

    monkeypatch.setattr(owner, name, hook)


@pytest.mark.parametrize("owner, name", [(_F, "__rmul__"), (_F, "__neg__"), (_F, "__bool__"), (al.interval, "F"),
                                         (_F, "__sub__"), (_F, "__pow__")])
def test_the_gate_reads_every_operator_and_name_the_original_statements_reach(monkeypatch, owner, name):
    assert al._native_ellipse(ep.Canonical(0))
    _delegating(monkeypatch, owner, name, [])
    assert not al._native_ellipse(ep.Canonical(0))


def test_a_real_clamp_leaves_an_int_for_the_reflected_product_and_the_hook_sees_it(monkeypatch):
    case = _CASES[2]                      # width 3/2: ``max(-1, ...)`` and ``min(1, ...)`` give the plain ints -1 and 1
    reference = _ellipse_run(case, 0, monkeypatch, native=False)
    assert _ellipse_run(case, 0, monkeypatch) == reference
    clamped = []
    _delegating(monkeypatch, _F, "__rmul__", clamped, keep=lambda args: args[1] in (-1, 1) and type(args[1]) is int)
    assert not al._native_ellipse(ep.Canonical(0))
    native = _ellipse_run(case, 0, monkeypatch)
    seen, clamped[:] = list(clamped), []
    original = _ellipse_run(case, 0, monkeypatch, native=False)
    assert seen and [args[1] for args in seen] == [args[1] for args in clamped]       # the original's own calls
    assert native == original == reference


def test_a_zero_straddling_square_calls_interval_f_and_the_hook_sees_it(monkeypatch):
    case = _CASES[3]                      # middle angle 0: the sine box is [0, 0], and ``interval._square`` forms ``F(0)``
    reference = _ellipse_run(case, 0, monkeypatch, native=False)
    calls = []
    _delegating(monkeypatch, al.interval, "F", calls)
    assert not al._native_ellipse(ep.Canonical(0))
    assert _ellipse_run(case, 0, monkeypatch) == reference and calls


@pytest.mark.parametrize("owner, name", [(al.interval, "_scale"), (al.interval, "_square"), (al.interval, "F"),
                                         (_F, "__sub__")])
def test_a_hook_set_between_the_point_step_and_the_radii_step_is_not_bypassed(monkeypatch, owner, name):
    case = _CASES[3]
    reference = _ellipse_run(case, 0, monkeypatch, native=False)
    assert _ellipse_run(case, 0, monkeypatch) == reference and al._native_ellipse(ep.Canonical(0))
    calls, original = [], al._Span._remember

    def remember(self, key, value):       # runs after the point step and before the radii step
        found = original(self, key, value)
        if key == "rho terms":
            _delegating(monkeypatch, owner, name, calls)
        return found

    monkeypatch.setattr(al._Span, "_remember", remember)
    assert _ellipse_run(case, 0, monkeypatch) == reference
    assert calls                          # the original radii statements ran through the hook


def _plain_inputs():
    center, u, v = (_F(1), _F(2), _F(3)), (_F(1, 2), _F(0), _F(1)), (_F(0), _F(1), _F(-1, 3))
    at, width = (_BOX(_F(-1, 4), _F(1, 4)), _BOX(_F(3, 4), _F(1))), _F(1, 8)
    return center, u, v, at, width, *al._rho_terms(center, u, v)


@pytest.mark.parametrize("owner, name", [(ep, "_plain_grid"), (ep, "_box_parts"), (ep, "_native_values"),
                                         (al.math, "lcm")])
def test_the_gate_and_the_integer_helpers_run_no_replaced_helper(monkeypatch, owner, name):
    center, u, v, at, width, terms, slope = _plain_inputs()
    expected = al._ellipse_point(center, u, v, at, width), al._ellipse_radii(terms, slope, width, at)
    assert None not in expected
    calls = []
    _delegating(monkeypatch, owner, name, calls)
    al._native_ellipse(ep.Canonical(0))
    found = al._ellipse_point(center, u, v, at, width), al._ellipse_radii(terms, slope, width, at)
    assert not calls                      # the original statements call none of them: no replacement runs here
    assert tuple(map(_shape, found)) == tuple(map(_shape, expected))


def test_an_exact_tuple_test_runs_no_metaclass_comparison():
    compared = []

    class Meta(type):
        def __eq__(cls, other):
            compared.append(other)
            return type.__eq__(cls, other)

        __hash__ = type.__hash__

    class Pair(tuple, metaclass=Meta):
        pass

    center, u, v, at, width, terms, slope = _plain_inputs()
    assert al._ellipse_point(center, u, v, Pair(at), width) is None
    assert al._ellipse_radii(terms, slope, width, Pair(at)) is None
    assert not compared                   # ``type(at) in (tuple, list)`` would have compared the metaclass
