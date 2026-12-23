"""The line stations of the first default full-turn walk are kept in its setup proof and replayed by later fresh walks.

``AngularLoop._classify`` of a fresh full-turn loop (default route, no poll, not projected) walks the loop's clearance
stations.  The seam ``LinePath`` stations (two controls) of that FIRST walk that ``_Span.uv_rho`` completed afresh are
frozen, at most ``al._STATION_RECORDS`` of them, as immutable pairs in the ``_SetupProof`` the walk's own setup kept.  A
later fresh walk that replays that setup indexes them in a map of its own and, for a record of the same span position,
the same typed ``t`` box, ``radial`` flag and engine state (``pi`` included), charges the recorded operations through
``_replay_charges`` and enters the two memo entries and the lift slot as the call would have.  Whatever else happens
(a miss, a hook, a poll, a budget that does not fit), the original call runs.  The answer, the operations at every
boundary and clearance test and every refusal must be the cold walk's.

The fixtures are those of ``test_r4_elliptic_domain_reuse`` (a full-turn Cylinder patch: two rulings, which are
``LinePath`` spans, and tilted elliptic edges).  Work is observed from outside with a profile hook, never by replacing a
guarded name of the production module.  "Evaluations" are the actual ``_Span._uv_rho`` calls (memo hits make none); the
baseline of a stations walk is the same walk with the proof's stations removed (its setup replayed all the same).
"""

import dataclasses
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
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


def _lines(calls):
    return [call for call in calls if call[0] == "polynomial"]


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


def _baseline(model, face, point, observer):
    """The walk of ``point`` with the proof's stations removed (the setup is replayed all the same); the proof is back
    afterwards."""
    slot = _slot(model)
    proof = slot[0]
    slot[0] = dataclasses.replace(proof, stations=())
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


def test_the_first_walk_keeps_bounded_immutable_line_stations_in_its_proof(monkeypatch):
    observer = base._observe(monkeypatch)
    model, face, proof, _, calls = _primed(observer)
    stations = proof.stations
    assert type(stations) is tuple and 1 <= len(stations) <= al._STATION_RECORDS <= 64
    assert al._frozen_value(stations) and al._frozen_value(proof.key)
    lines = {index for index, span in enumerate(_bound(model, face).spans) if span.kind == "polynomial"}
    assert len(lines) == 2
    keys = [key for key, _ in stations]
    assert len(set(keys)) == len(keys)                       # one record per (span position, t, radial)
    assert all(type(pair) is tuple and len(pair) == 2 for pair in stations)
    assert {key[0] for key in keys} <= lines                 # only the straight spans are recorded
    assert all(type(key[1]) is al.Fraction and type(key[2]) is al.Fraction and type(key[3]) is bool for key in keys)
    assert len(stations) <= len(_lines(calls))               # a record is a station the cold walk evaluated
    for _, record in stations:
        assert len(record) == 7 and type(record[1]) is int and record[1] > 0       # the operations it charged


def test_a_later_fresh_walk_replays_the_stations_with_the_cold_answer_and_operations(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    cold, cold_calls = _cold(point, observer)
    model, face, proof, first, first_calls = _primed(observer, point)
    assert first == cold and len(first_calls) == len(cold_calls)              # gathering changes nothing
    stations = proof.stations
    baseline, baseline_calls = _baseline(model, face, point, observer)
    assert baseline == cold and base._replayed(observer, proof)
    warm, warm_calls = _measure(model, face, point, observer)
    assert warm == cold                                      # bitwise answer, and the operations of every test
    assert base._replayed(observer, proof) and base._proof(model) is proof and proof.stations is stations
    saved = len(_lines(baseline_calls)) - len(_lines(warm_calls))
    assert 1 <= saved <= len(stations)                       # observed reuse, never beyond the records
    assert len(baseline_calls) - len(warm_calls) == saved    # no other span's work changed
    assert [call for call in warm_calls if call[0] != "polynomial"] == [
        call for call in baseline_calls if call[0] != "polynomial"]
    assert all(call in _lines(baseline_calls) for call in _lines(warm_calls))   # nothing evaluated that was not before


def test_other_points_replay_the_stations_they_share_and_walk_the_rest_cold(monkeypatch):
    observer = base._observe(monkeypatch)
    cold = [_cold(point, observer)[0] for point in base._points()]
    model, face, proof, first, _ = _primed(observer)
    assert first == cold[0]
    saved = []
    for point, reference in zip(base._points(), cold):
        _, baseline_calls = _baseline(model, face, point, observer)
        result, calls = _measure(model, face, point, observer)
        assert result == reference
        assert base._proof(model) is proof                   # the proof, its stations included, is never replaced
        saved.append(len(_lines(baseline_calls)) - len(_lines(calls)))
        assert len(baseline_calls) - len(calls) == saved[-1]
    assert all(0 <= count <= len(proof.stations) for count in saved) and saved[0] >= 1


@pytest.mark.parametrize("tamper", ["engine state", "radial flag", "other position"])
def test_a_record_that_does_not_match_is_a_miss_and_the_walk_is_cold(monkeypatch, tamper):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    _, baseline_calls = _baseline(model, face, point, observer)
    pairs = []
    for key, record in proof.stations:
        if tamper == "engine state":
            record = (("other",), *record[1:])
        elif tamper == "radial flag":
            key = (*key[:3], not key[3])        # the walk never asks one t with both flags: no key is asked for
        else:
            key = (-1, *key[1:])
        pairs.append((key, record))
    tampered = dataclasses.replace(proof, stations=tuple(pairs))
    _slot(model)[0] = tampered
    warm, calls = _measure(model, face, point, observer)
    assert warm == reference
    assert len(calls) == len(baseline_calls)                 # no station was replayed
    assert base._replayed(observer, tampered)                # the setup itself still is


_STATION = al._station_uv_rho.__code__
_STATE = al._engine_state.__code__


def _station_states(action):
    """``(result, states, found, missing)`` of ``action()``: the ``_engine_state`` calls that ``_station_uv_rho`` itself
    makes, and its replaying calls (a ledger with no ``taken`` list) whose key has a record, or has none."""
    states, found, missing = [], [], []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event != "call":
            return
        if frame.f_code is _STATION:
            held = frame.f_locals
            ledger, t = held["ledger"], held["t"]
            if ledger is not None and ledger.taken is None and type(t) is al.Box:
                key = (held["position"], t.lo, t.hi, held["radial"])
                (found if key in ledger.replay else missing).append(key)
        elif frame.f_code is _STATE and frame.f_back is not None and frame.f_back.f_code is _STATION:
            states.append(frame)

    sys.setprofile(hook)
    try:
        result = action()
    finally:
        sys.setprofile(previous)
    return result, states, found, missing


def test_a_replay_without_a_record_runs_the_call_before_reading_the_engine_state(monkeypatch):
    assert al._native_key_hashing()                          # the snapshot holds the two entries: the early miss is on
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    result, states, found, missing = _station_states(lambda: _measure(model, face, point, observer))
    assert result[0] == reference                            # the answer and the operations of every test are the cold walk's
    assert len(states) <= len(found)                         # a state is read only for a key that has a record
    # Every key tampered to a position that is never asked: a miss at every station, no state read there.
    other = tuple((( -1, *key[1:]), record) for key, record in proof.stations)
    _slot(model)[0] = dataclasses.replace(proof, stations=other)
    result, states, found, missing = _station_states(lambda: _measure(model, face, point, observer))
    assert result[0] == reference and not found and missing and not states
    _slot(model)[0] = proof


def test_a_replaced_fraction_hash_or_equality_keeps_the_original_order_of_the_replay(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    for name in ("__hash__", "__eq__"):
        native = vars(al.Fraction)[name]
        with monkeypatch.context() as scope:
            scope.setattr(al.Fraction, name, lambda *args, _native=native: _native(*args))
            if name == "__eq__":
                scope.setattr(al.Fraction, "__hash__", vars(al.Fraction)["__hash__"])
            assert not al._native_key_hashing()
            result, _, found, _ = _station_states(lambda: _measure(model, face, point, observer))
            assert result[0] == reference                     # the answer and operations are the cold walk's, replay or not
            assert not al._native_key_hashing() and (found is not None)
    assert al._native_key_hashing()


def test_a_record_of_another_engine_state_does_not_match(monkeypatch):
    observer = base._observe(monkeypatch)
    _, _, proof, _, _ = _primed(observer)
    record = proof.stations[0][1]
    engine = al.Canonical(1)
    engine.pi()
    assert al._bits_equal(record[0], al._engine_state(engine))
    unmade = al.Canonical(1)
    other = al.Canonical(2)
    other.pi()
    assert not al._bits_equal(record[0], al._engine_state(unmade))
    assert not al._bits_equal(record[0], al._engine_state(other))


def test_a_station_cap_bounds_what_is_kept(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    monkeypatch.setattr(al, "_STATION_RECORDS", 2)
    model, face, proof, first, _ = _primed(observer, point)
    assert len(proof.stations) == 2 and first == reference
    warm, _ = _measure(model, face, point, observer)
    assert warm == reference and base._proof(model) is proof and len(proof.stations) == 2


@pytest.mark.parametrize("name", ["_station_uv_rho", "_held_lift", "_lifted_atan2", "_near_zero_atan", "_atan_unit",
                                  "_terminal_atan", "_native_atan_chain", "_plain_reference", "_StationLedger",
                                  "_native_lift_route",
                                  "_native_key_hashing"])
def test_a_replaced_station_dependency_disables_the_replay(monkeypatch, name):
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


def test_a_replaced_mul_outward_of_the_atan_chain_disables_the_replay(monkeypatch):
    """``_setup_native`` runs ``_native_atan_chain`` after its identity: a replaced ``exact_predicates._mul_outward``
    (which the tiny arctangent shortcut and the original chain both call) is seen by the setup and the stations."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = ep._mul_outward

    def counting(*args, **kwargs):
        return original(*args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(ep, "_mul_outward", counting)
        assert not al._native_atan_chain() and not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)       # a wholly cold walk
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._native_atan_chain() and al._setup_native()


_LEDGER = vars(al.AngularLoop)["_setup_ledger"].__code__


def _handed(action):
    """``(result, setups)``: the ``setup`` argument of every ``_setup_ledger`` call that ``action()`` made."""
    seen = []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and frame.f_code is _LEDGER:
            seen.append(frame.f_locals["setup"])

    sys.setprofile(hook)
    try:
        result = action()
    finally:
        sys.setprofile(previous)
    return result, seen


def test_the_walk_hands_the_ledger_a_capture_token_or_the_very_proof_it_replayed(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    model, face = base._model()
    _, cold = _handed(lambda: base._run(model, face, point, observer))
    proof = base._proof(model)
    assert isinstance(proof, al._SetupProof) and cold and all(type(item) is tuple and len(item) == 6 for item in cold)
    _, warm = _handed(lambda: base._run(model, face, point, observer))
    assert base._replayed(observer, proof) and warm and all(item is proof for item in warm)


def test_the_rulings_are_vertical_and_both_keep_their_stations_though_their_lift_hits_the_held_slot(monkeypatch):
    """The fixture's two ``LinePath`` rulings stay at one (x, y): ``_Span._lift_pair`` hits the lift the setup left in
    the span's slot at every station and keeps the slot object, which the gathering walk accepts only for the very key
    of the call (``_held_lift``)."""
    observer = base._observe(monkeypatch)
    model, face, proof, _, _ = _primed(observer)
    lines = {index: span for index, span in enumerate(_bound(model, face).spans) if span.kind == "polynomial"}
    assert len(lines) == 2
    for span in lines.values():
        first, last = span.coefficients
        assert first[:2] == last[:2] and first[2] != last[2]                   # vertical: the transverse part repeats
    assert set(lines) <= {key[0] for key, _ in proof.stations}
    # A lifted ray keeps going through ``_lift_pair``: its records hold the lift (an oblique station's do not).
    assert all(record[2][0] is not record[2][1] and record[4] is not None for key, record in proof.stations
               if key[0] in lines)


def test_a_lift_slot_that_is_not_the_calls_own_is_no_station():
    assert al._held_lift(None, None, None, None, None) is False
    assert al._held_lift(None, None, (None,) * 3, ((None,),), (None,) * 5) is False
    assert al._held_lift(None, None, (None,) * 4, ((None,),), (None,) * 5) is False     # no shared lift key


@pytest.mark.parametrize("name", ["_expire", "_setup_ledger", "_setup_keep"])
def test_a_replaced_loop_member_disables_the_replay(monkeypatch, name):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = getattr(al.AngularLoop, name)

    def counting(self, *args, **kwargs):
        return original(self, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(al.AngularLoop, name, counting)
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._setup_native()


def test_a_replaced_lift_keeps_no_proof_and_no_stations(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, _ = _cold(point, observer)
    original = vars(al._Span)["_lift_pair"]
    monkeypatch.setattr(al._Span, "_lift_pair", lambda self, engine, found: original(self, engine, found))
    model, face = base._model()
    for _ in range(2):
        assert base._run(model, face, point, observer) == reference
    assert base._proof(model) is None


@pytest.mark.parametrize("options", [dict(), dict(projected=True)])
def test_a_walk_with_a_poll_or_a_projected_walk_never_uses_the_stations(monkeypatch, options):
    observer = base._observe(monkeypatch)
    uv = (0.12, 0.5)
    reference, reference_calls = _counted(lambda: base._direct(*base._model(), uv, **options))
    model, face = base._model()
    _, proof = base._prime(model, face, observer)
    assert proof.stations
    walk, calls = _counted(lambda: base._direct(model, face, uv, **options))
    assert walk == reference                                 # verdict and polls
    assert len(calls) == len(reference_calls)                # as many evaluations as a never primed model's
    assert base._proof(model) is proof and proof.stations


class _Cancelled(Exception):
    pass


@pytest.mark.parametrize("after", [2, 9, 40])
def test_a_cancelled_walk_raises_the_same_and_keeps_the_proof(monkeypatch, after):
    observer = base._observe(monkeypatch)
    uv = (0.12, 0.5)

    def walk(model, face):
        bound, polls = _bound(model, face), []

        def check():
            polls.append(None)
            if len(polls) > after:
                raise _Cancelled

        try:
            return "ok", bound.classify(uv, model.tolerance.length, check=check), len(polls)
        except _Cancelled:
            return "cancelled", len(polls)
        except Exception as error:                            # the refusal of a walk, whatever it says
            return "refused", type(error).__name__, str(error), len(polls)

    reference, reference_calls = _counted(lambda: walk(*base._model()))
    model, face = base._model()
    _, proof = base._prime(model, face, observer)
    found, calls = _counted(lambda: walk(model, face))
    assert found == reference and len(calls) == len(reference_calls)
    assert base._proof(model) is proof


def test_a_walk_on_a_warm_loop_never_uses_the_stations(monkeypatch):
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


def test_a_stored_field_changed_in_place_is_not_answered_from_the_stations(monkeypatch):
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


def test_threads_sharing_a_primed_model_match_cold_walks():
    """No lock and no shared mutable record: a reader's map is its own, a racing proof replacement only recomputes."""
    model, face = base._model()
    points = base._points()
    reference = [base._outcome(*base._model(), point) for point in points]
    base._outcome(model, face, points[0])                    # prime
    assert base._proof(model).stations
    readers = 2
    barrier = Barrier(readers, timeout=30)

    def read(index):
        barrier.wait()
        return [base._outcome(model, face, points[(index + step) % len(points)]) for step in range(len(points))]

    with ThreadPoolExecutor(readers) as pool:
        found = list(pool.map(read, range(readers)))
    for index, outcomes in enumerate(found):
        assert outcomes == [reference[(index + step) % len(points)] for step in range(len(points))]


# -------------------------------------------------- the warm setup stands on the line and arc publication it replays


_LINE_PUBLICATION = ["_native_line_points", "_line_rows", "_binary64", "_ends", "_float_box", "_up", "_down",
                     "exact", "Box", "Fraction"]


@pytest.mark.parametrize("name", _LINE_PUBLICATION)
def test_a_replaced_line_publication_helper_disables_the_warm_setup_and_is_called(monkeypatch, name):
    """A primed model holds a proof whose replay skips the whole publication of the loop's lines. Replacing a helper of
    it (the line points and rows, the float boxes and their roundings, the end boxes, the binary64 conversion) is seen
    by ``_setup_native`` before the replay: the walk is the cold one, and it calls the replacement (it is not hidden)."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    published, seen = al._published_span, []
    original = getattr(published, name)

    def counting(*args, **kwargs):
        seen.append(name)
        return original(*args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(published, name, counting)
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)       # a wholly cold walk
        assert seen                                                              # which reached the replacement
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._setup_native()


@pytest.mark.parametrize("name", ["_box", "_const", "_trig_bound", "_ellipse_deviation", "_singleton_points"])
def test_a_replaced_arc_publication_helper_disables_the_warm_setup(monkeypatch, name):
    """The arcs' publication helpers the walk of this loop reaches only at some parameters: the replay is declined
    all the same, and the walk (which calls the replacement where it reaches it) is the cold one."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = getattr(al._published_span, name)
    with monkeypatch.context() as scope:
        scope.setattr(al._published_span, name, lambda *args, **kwargs: original(*args, **kwargs))
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)
        assert not base._replayed(observer, proof) and base._proof(model) is proof
    assert al._setup_native()


@pytest.mark.parametrize("name", ["_MAGNITUDE", "_TINY", "NUMPY_ULPS", "_ZERO"])
def test_a_changed_publication_constant_disables_the_warm_setup(monkeypatch, name):
    original = getattr(al._published_span, name)
    assert al._setup_native()
    with monkeypatch.context() as scope:
        scope.setattr(al._published_span, name, original * 2)
        assert not al._setup_native()
    assert al._setup_native()


def test_a_replaced_line_path_slot_disables_the_warm_setup_and_is_read(monkeypatch):
    """``_published_span._line_rows`` reads ``LinePath.start`` and ``end`` through the class's own slots: a replaced
    accessor is the setup's dependency too, and the cold walk reads it (through the general route)."""
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    slot, reads = vars(al.LinePath)["start"], []

    def read(self):
        reads.append(self)
        return slot.__get__(self, al.LinePath)

    with monkeypatch.context() as scope:
        scope.setattr(al.LinePath, "start", property(read, lambda self, value: slot.__set__(self, value)))
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)
        assert reads and not base._replayed(observer, proof) and base._proof(model) is proof
    assert vars(al.LinePath)["start"] is slot and al._setup_native()


def test_the_published_dependencies_are_named_in_the_setup():
    held = al._NATIVE_SETUP_DEPENDENCIES
    for name in al._PUBLISHED_DEPENDENCIES:
        found = vars(al._published_span).get(name)
        assert found is not None and any(item is found for item in held), name
    assert any(item is al._lift_chain_native for item in held) and al._lift_chain_native()
    members = {owner: dict(items) for owner, items in al._NATIVE_SETUP_MEMBERS}
    assert set(members[al.LinePath]) == {"start", "end", "evaluate"}
    assert all(type(members[al.LinePath][name]) is not type(None) for name in ("start", "end"))


def test_a_rebound_arc_reduction_prevents_replaying_published_points(monkeypatch):
    from anygeometry import r4_oblique_cone_section as section

    assert al._setup_native()
    original = section.section_sincos
    monkeypatch.setattr(section, "section_sincos", lambda *args: original(*args))
    assert not al._setup_native()


# ------------------------------------------------------ a station of the span's own point (an oblique line)


def _oblique_station(engine, bound):
    """A seam ``LinePath`` span of ``bound`` whose line is oblique (its transverse part varies), keeping the source,
    reference, scale and widths of the vertical ruling it is made from (the published hull then also holds that
    ruling's points, which only widens the enclosure)."""
    seam = next(span for span in bound._chain(engine)
                if span.kind == "polynomial" and not span.reverse and span.alias_span is None)
    first, last = seam.coefficients
    oblique = dataclasses.replace(
        seam, coefficients=(first, (first[0] - Fraction(1, 8), first[1] + Fraction(1, 8), last[2])))
    assert oblique.reference is not None and type(oblique.source) is al.LinePath
    return oblique


def _pi_engine():
    engine = al.Canonical(1)
    engine.pi()
    return engine


def test_an_oblique_line_station_is_kept_without_a_lift_and_replayed_leaving_the_slot_alone():
    model, face = base._model()
    bound = _bound(model, face)
    oblique = _oblique_station(al.Canonical(1), bound)
    engine = _pi_engine()
    # A lift held by the slot (another t): the station must leave exactly this entry in place.
    held_t = al.Box(Fraction(3, 4), Fraction(7, 8))
    oblique._lift_pair(engine, oblique._points(engine, held_t)[0])
    held = oblique._lift_memo[0]
    assert held is not None
    t = al.Box(Fraction(1, 4), Fraction(1, 2))
    ledger = al._StationLedger(None, [])
    before = engine.operations
    found = al._station_uv_rho(ledger, oblique, 0, engine, t, True)
    charged = engine.operations - before
    assert oblique._lift_memo[0] is held                                   # untouched
    (key, record), = ledger.taken
    assert key == (0, t.lo, t.hi, True) and record[1] == charged and record[3] is found
    assert record[2][0] is record[2][1]                                    # the span's own point was lifted
    assert record[4] is record[5] is record[6] is None                     # no axial lift in the record
    assert al._frozen_value(record)
    # The call itself, on an equal span with the same held slot, is the replayed record.
    twin = dataclasses.replace(oblique)
    other = _pi_engine()
    twin._lift_pair(other, twin._points(other, held_t)[0])
    twin_held = twin._lift_memo[0]
    seen = other.operations
    replayed = al._station_uv_rho(al._StationLedger({key: record}, None), twin, 0, other, t, True)
    assert replayed is record[3] and replayed == found
    assert other.operations - seen == charged and twin._lift_memo[0] is twin_held
    assert twin._memo[("points", 1, Fraction, t.lo, Fraction, t.hi)] is record[2]
    assert twin._memo[("uv_rho", 1, Fraction, t.lo, Fraction, t.hi, True)] is found
    # The cold call of that span forms the same values and charges.
    cold, cold_engine = dataclasses.replace(oblique), _pi_engine()
    cold._lift_pair(cold_engine, cold._points(cold_engine, held_t)[0])
    start = cold_engine.operations
    assert cold.uv_rho(cold_engine, t, radial=True) == found and cold_engine.operations - start == charged


def test_an_oblique_station_replay_falls_at_the_original_operation_when_it_does_not_fit():
    model, face = base._model()
    oblique = _oblique_station(al.Canonical(1), _bound(model, face))
    engine = _pi_engine()
    t = al.Box(Fraction(1, 4), Fraction(1, 2))
    ledger = al._StationLedger(None, [])
    before = engine.operations
    al._station_uv_rho(ledger, oblique, 0, engine, t, True)
    charged = engine.operations - before
    (key, record), = ledger.taken
    for room in (charged - 1, charged, charged + 1):
        limit = ep._MAX_OPERATIONS
        replay_engine, cold_engine = _pi_engine(), _pi_engine()
        for subject in (replay_engine, cold_engine):
            subject.operations = limit - room
        replayed = dataclasses.replace(oblique)
        cold = dataclasses.replace(oblique)
        try:
            one = ("value", al._station_uv_rho(al._StationLedger({key: record}, None), replayed, 0, replay_engine, t,
                                               True))
        except al._BudgetExhausted:
            one = ("refused",)
        try:
            two = ("value", cold.uv_rho(cold_engine, t, radial=True))
        except al._BudgetExhausted:
            two = ("refused",)
        assert one == two and replay_engine.operations == cold_engine.operations


# ------------------------------------- a second reader of the same freshly bound loop contests the walk's capture
#
# The first default walk of a freshly bound loop keeps its setup (and then its stations) in the model's proof slot, and
# the charges it keeps are those of a COLD setup.  Another reader of the SAME bound loop (the loop is shared: the stored
# chart reuses it) that fills the loop's memo or its spans' memos before or meanwhile leaves that walk warm entries, so a
# proof built from them would under-charge every later replay.  Nothing below replaces a name of the production module
# (but the one guard test at the end): the second reader is a real production call (a default, projected or polled
# walk, the closure check, the partition), on its own engine, run at a chosen production call of the first walk: in a
# profile hook, which is the only way into the middle of one thread's walk, or between the calls of the walk's own setup,
# made by hand in ``_classify``'s order.  The second reader never captures; the walk it contests keeps nothing it
# could have under-charged, and the next fresh walk on the UNTOUCHED slot charges exactly what a cold walk charges.

_CHAIN = vars(al.AngularLoop)["_chain"].__code__
_CLOSURE_CHECK = vars(al.AngularLoop)["_check_closure"].__code__
_SETUP_END = vars(al.AngularLoop)["_setup_end"].__code__
_SETUP_KEEP = vars(al.AngularLoop)["_setup_keep"].__code__
_FROZEN = al._frozen_value.__code__
_UV, _OTHER_UV = (0.12, 0.5), (0.31, 0.45)
_REFUSALS = (al.TrimMembershipRefusal, al._BudgetExhausted)


def _called(code):
    return lambda frame: frame.f_code is code


def _called_by(code, caller):
    return lambda frame: frame.f_code is code and frame.f_back is not None and frame.f_back.f_code is caller


# Where the second reader comes in: the production call that names it, and whether it is the LAST such call of the walk
# (the last ``_frozen_value`` of ``_setup_end`` and of ``_setup_keep`` read the last snapshot of what they publish).
_POINTS = {
    "before the chain": (_called(_CHAIN), False),
    "before the closure": (_called(_CLOSURE_CHECK), False),
    "last snapshot of the setup": (_called_by(_FROZEN, _SETUP_END), True),
    "first station": (_called(_STATION), False),
    "last snapshot of the stations": (_called_by(_FROZEN, _SETUP_KEEP), True),
}


def _quiet(action):
    try:
        action()
    except _REFUSALS:
        pass                # a refusal of the reader after its first read of the loop changes nothing the schedule is about


_READERS = {
    "default walk": lambda bound, length: _quiet(lambda: bound.classify(_OTHER_UV, length)),
    "projected walk": lambda bound, length: _quiet(lambda: bound.classify(_OTHER_UV, length, projected=True)),
    "polled walk": lambda bound, length: _quiet(lambda: bound.classify(_OTHER_UV, length, check=lambda: None)),
    "partition": lambda bound, length: _quiet(lambda: bound._loop_ends(al.Canonical(1), True)),
    "closure check": lambda bound, length: _quiet(lambda: bound.require_closed(length)),
}
# The closure check writes nothing once the loop is closed: it is a contender only until the walk's own closure.
_CONTESTED = [(point, reader) for point in _POINTS for reader in _READERS
              if reader != "closure check" or point in ("before the chain", "before the closure")]


def _reference(observer):
    """The uncontended first default walk of a fresh model: its verdict, the operations at each boundary and clearance
    test, the proof it keeps (stations included) and how many times it makes each call of ``_POINTS``."""
    model, face = base._model()
    length = model.tolerance.length
    bound = _bound(model, face)
    counts = dict.fromkeys(_POINTS, 0)
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call":
            for name, (match, _) in _POINTS.items():
                counts[name] += bool(match(frame))

    observer.events.clear()
    sys.setprofile(hook)
    try:
        verdict = bound.classify(_UV, length)
    finally:
        sys.setprofile(previous)
    proof = _slot(model)[0]
    assert isinstance(proof, al._SetupProof) and proof.stations
    assert all(counts.values()) and counts["last snapshot of the stations"] == 1
    return types.SimpleNamespace(length=length, verdict=verdict, events=observer.walk(), proof=proof, counts=counts)


def _contended(ref, point, reader):
    """``(model, face, bound, verdict)`` of the first default walk of a fresh model, interrupted ``reader`` at ``point``
    (inside the call of the production code that ``point`` names, before its first statement): the reader runs once, on
    this thread, on the very loop the walk is walking, with an engine of its own."""
    model, face = base._model()
    bound = _bound(model, face)
    match, last = _POINTS[point]
    nth = ref.counts[point] if last else 1
    seen, fired = [0], []
    previous = sys.getprofile()

    def hook(frame, event, arg):
        if previous is not None:
            previous(frame, event, arg)
        if event == "call" and not fired and match(frame):
            seen[0] += 1
            if seen[0] == nth:
                fired.append(True)
                _READERS[reader](bound, ref.length)

    sys.setprofile(hook)
    try:
        verdict = bound.classify(_UV, ref.length)
    finally:
        sys.setprofile(previous)
    assert fired, "the second reader never came in"
    return model, face, bound, verdict


def _later_walk(model, face, ref, observer, bound):
    """The default walk of a FRESH bound loop on the model's slot as it is (the slot is not touched): the verdict and
    the operations at each boundary and clearance test are those of the uncontended cold walk. Returns the slot's proof."""
    later = _bound(model, face)
    assert later is not bound
    observer.events.clear()
    assert later.classify(_UV, ref.length) == ref.verdict
    assert observer.walk() == ref.events
    return _slot(model)[0]


def _the_cold_proof(proof, ref, stations):
    assert isinstance(proof, al._SetupProof) and proof.count == ref.proof.count and al._bits_equal(proof.key, ref.proof.key)
    assert al._bits_equal(proof.stations, ref.proof.stations if stations else ())


@pytest.mark.parametrize("point, reader", _CONTESTED)
def test_a_second_reader_of_the_same_loop_denies_the_capture_wherever_it_comes_in(monkeypatch, point, reader):
    observer = base._observe(monkeypatch)
    ref = _reference(observer)
    model, face, bound, verdict = _contended(ref, point, reader)
    slot = _slot(model)
    assert verdict == ref.verdict                           # the answer is the uncontended walk's
    held = slot[0]
    if point in ("first station", "last snapshot of the stations"):
        # The setup was done (alone, cold) before the reader came: its proof is the cold one, the stations are not kept.
        _the_cold_proof(held, ref, False)
    else:
        assert held is None                                 # the reader never captures, and the walk keeps nothing
    # The next fresh loop on the UNTOUCHED slot: the walk (replayed or cold) charges what the cold walk charged.
    proof = _later_walk(model, face, ref, observer, bound)
    if held is None:
        _the_cold_proof(proof, ref, True)                   # nothing contended it: the full proof, stations included
    else:
        assert proof is held                                # replayed, not replaced
        slot[0] = None
        _the_cold_proof(_later_walk(model, face, ref, observer, bound), ref, True)


def test_a_reader_that_only_reads_the_closed_loop_does_not_contest_the_capture(monkeypatch):
    """``require_closed`` of a loop whose closure is done writes nothing (it returns at the memo's entry): the walk keeps
    its proof and its stations, as it does with no second reader."""
    observer = base._observe(monkeypatch)
    ref = _reference(observer)
    model, face, bound, verdict = _contended(ref, "first station", "closure check")
    held = _slot(model)[0]
    assert verdict == ref.verdict and isinstance(held, al._SetupProof) and held.count == ref.proof.count
    assert held.stations and al._bits_equal(held.stations, ref.proof.stations)


def _setup_by_hand(model, face, length, between=None):
    """The setup of a default walk, call by call in ``_classify``'s order, on a freshly bound loop, with the second reader
    ``between = (stage, reader)`` called at that stage: the bound loop, the walk's end done."""
    bound = _bound(model, face)
    engine = al.Canonical(1)
    engine.pi()
    tolerance = al.exact(length)
    bound.require_fold_continuity(tolerance)
    token = bound._setup_begin(engine, tolerance, None)
    assert type(token) is tuple and len(token) == 6

    def stage(name):
        if between is not None and between[0] == name:
            between[1](bound, length)

    stage("after the begin")
    bound._chain(engine)
    stage("after the chain")
    bound._check_closure(engine, tolerance)
    stage("after the closure")
    bound._setup_end(engine, token)
    bound._setup_keep(token, None)
    return bound


@pytest.mark.parametrize("stage", ["after the begin", "after the chain", "after the closure"])
@pytest.mark.parametrize("reader", list(_READERS))
def test_a_reader_scheduled_by_hand_between_the_calls_of_the_setup_denies_it(monkeypatch, reader, stage):
    """Same thread, two engines, direct scheduling: no profile hook, no walk of the first reader's own."""
    observer = base._observe(monkeypatch)
    ref = _reference(observer)
    model, face = base._model()
    length = model.tolerance.length
    assert length == ref.length
    bound = _setup_by_hand(model, face, length, (stage, _READERS[reader]))
    held = _slot(model)[0]
    if reader == "closure check" and stage == "after the closure":
        _the_cold_proof(held, ref, False)                   # a reader that writes nothing: the walk's own cold proof
    else:
        assert held is None                                 # including a default walk: the second reader never captures
    # The next fresh loop on the UNTOUCHED slot charges what the cold walk charged (the defect: 2049 -> 0 / 440 and
    # a later walk under-charged), then the slot is cleared and the capture of a fresh walk is the full cold proof.
    proof = _later_walk(model, face, ref, observer, bound)
    if held is not None:
        assert proof is held
        _slot(model)[0] = None
        proof = _later_walk(model, face, ref, observer, bound)
    _the_cold_proof(proof, ref, True)


def test_a_loop_another_engine_has_read_stays_denied_for_every_later_walk(monkeypatch):
    """The mark is sticky: once two engines have read a bound loop, a third default walk on it captures nothing."""
    observer = base._observe(monkeypatch)
    ref = _reference(observer)
    model, face = base._model()
    bound = _bound(model, face)
    _READERS["projected walk"](bound, ref.length)           # one engine reads the fresh loop
    _READERS["partition"](bound, ref.length)                # then another one
    assert bound.classify(_UV, ref.length) == ref.verdict   # a third, whose walk is neither a replay nor a capture
    assert _slot(model)[0] is None
    _the_cold_proof(_later_walk(model, face, ref, observer, bound), ref, True)


# Dependency guards (they name the production helper of the reader mark; the schedules above do not).

def test_the_reader_mark_is_named_in_the_setup():
    members = {owner: dict(items) for owner, items in al._NATIVE_SETUP_MEMBERS}
    assert members[al.AngularLoop]["_sole_reader"] is not None
    assert members[al.AngularLoop]["_sole_reader"] is vars(al.AngularLoop)["_sole_reader"]
    # The slot descriptor of the mark itself, not only its helper.
    assert members[al.AngularLoop]["_reader"] is not None
    assert members[al.AngularLoop]["_reader"] is vars(al.AngularLoop)["_reader"]
    assert al._setup_native()


def test_a_replaced_reader_mark_disables_the_capture_and_the_replay(monkeypatch):
    observer = base._observe(monkeypatch)
    point = base._points()[0]
    reference, reference_calls = _cold(point, observer)
    model, face, proof, _, _ = _primed(observer, point)
    original = vars(al.AngularLoop)["_sole_reader"]
    with monkeypatch.context() as scope:
        scope.setattr(al.AngularLoop, "_sole_reader", lambda *args, **kwargs: original(*args, **kwargs))
        assert not al._setup_native()
        result, calls = _measure(model, face, point, observer)
        assert result == reference and len(calls) == len(reference_calls)       # a wholly cold walk
        assert not base._replayed(observer, proof) and base._proof(model) is proof
        empty_model, empty_face = base._model()                                  # and nothing is kept
        again, _ = _measure(empty_model, empty_face, point, observer)
        assert again == reference and base._proof(empty_model) is None
    assert al._setup_native()
