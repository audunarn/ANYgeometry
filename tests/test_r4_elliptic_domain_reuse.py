"""Default-route projection onto a full-turn Cylinder trimmed by 2 Straight + 2-4 EllipticArc edges replays the setup.

``GeometryModel._material_domain`` builds a FRESH ``MaterialDomain`` for every such projection (a domain is never
reused: a warmed classifier would change the operations of every later query).  What repeats is only the completed,
query independent setup of the first angular walk on a freshly bound loop (``AngularLoop._classify``: seam chain,
span ends, connector closure).  The model carries the last completed one in one slot (``_material_domain_cache[-1]``,
cleared with the cache at edits); a fresh walk replays it only after it has proved every input equal, natively, and
only while the replayed operations stay below the renewal cutoff and the operation limit.  Every answer, refusal,
operation count and poll must be bit for bit that of the cold walk.
"""

import contextlib
import sys

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, GeometryModel
from anygeometry import exact_predicates as ep
from anygeometry import material_arrangement as ma
from anygeometry import r4_angular_loop as al
from anygeometry.exact_curves import EllipticArc
from anygeometry.runtime_diagnostics import collect_runtime_diagnostics
from anygeometry.surfaces import Cylinder

SLOT = -1
# The original code objects the observer looks for: a completed ``_replay_charges`` called by ``_setup_replay``.
_REPLAY_CODE = al._replay_charges.__code__
_REPLAY_CALLER = vars(al.AngularLoop)["_setup_replay"].__code__


@pytest.fixture(autouse=True)
def native_classes(monkeypatch):
    """An earlier test (a pickle or copy of a ``Box``, ``Fraction`` or ``Canonical``, or on CPython 3.14 any read of
    ``cls.__annotations__``) may have added an incidental entry (``__slotnames__``, ``__annotations_cache__``,
    ``__annotate_func__``) to a native class namespace. Exercise the cold state for this test regardless of earlier
    reads. Hide only those entries absent from the import-time snapshot. Python rebuilds them on demand and
    ``monkeypatch`` restores the same objects at teardown. The production gates are unchanged."""
    for cls, snapshot in ((ep.Box, "_NATIVE_BOX_NAMESPACE"), (ep.Fraction, "_NATIVE_FRACTION_NAMESPACE"),
                          (ep.Canonical, "_NATIVE_CANONICAL_NAMESPACE")):
        original = getattr(ep, snapshot, None)
        if original is None:
            continue
        for name in ("__slotnames__", "__annotations_cache__", "__annotate_func__"):
            if name in vars(cls) and name not in set(dict(original)):
                monkeypatch.delattr(cls, name)
    assert ep._native_values() and al._setup_native()


@pytest.fixture(autouse=True)
def walk_only(monkeypatch):
    """These tests are about the exact walk and what it reuses, so every query goes to it: the kept boxes that answer
    repeated points inside a face without a walk (``r4_loop_cover``, tests/test_r4_loop_cover.py) and the kept pieces of
    the walk (``r4_walk_tree``, tests/test_r4_walk_tree.py) are set aside."""
    from anygeometry.r4_loop_cover import CoverUse
    from anygeometry.r4_walk_tree import TreeUse

    for kept in (CoverUse, TreeUse):
        monkeypatch.setattr(kept, "of", classmethod(lambda cls, model, face_id: None))


def _ellipse(z, tilt, start, sweep):
    return EllipticArc((0., 0., z), (1., 0., tilt), (0., 1., 0.), start, sweep)


def _chain(model, arcs):
    ids = [model.add_point(*map(float, arcs[0].evaluate(np.asarray((0.,)))[0]))]
    edges = []
    for arc in arcs:
        ids.append(model.add_point(*map(float, arc.evaluate(np.asarray((1.,)))[0])))
        edges.append(model.add_curve(ids[-2], ids[-1], arc))
    return ids, edges


def _patch(model, first=.3, last=1.4, bottom=1, top=1):
    """A patch of the radius-1 full-turn cylinder: two rulings, ``bottom`` + ``top`` tilted elliptic edges.

    The top edges are stored in the bottom's direction, so the loop uses them reversed."""
    cylinder = Cylinder((0., 0., 0.), (0., 0., 1.), (1., 0., 0.), 1., 2.)
    def arcs(z, tilt, pieces):
        angles = np.linspace(first, last, pieces + 1)
        return [_ellipse(z, tilt, float(a), float(b - a)) for a, b in zip(angles, angles[1:])]
    low_ids, low_edges = _chain(model, arcs(.5, .2, bottom))
    high_ids, high_edges = _chain(model, arcs(1.5, -.2, top))
    right = model.add_line(low_ids[-1], high_ids[-1])
    left = model.add_line(high_ids[0], low_ids[0])
    return model.add_face([*low_edges, right, *high_edges, left], surface=cylinder)


def _model(**shape):
    model = GeometryModel()
    return model, _patch(model, **shape)


def _points():
    angles, heights = (.6, .9, 1.1), (.95, 1.05, 1.15)
    return [np.asarray((1.1 * np.cos(a), 1.1 * np.sin(a), z)) for a in angles for z in heights]


def _outcome(model, face, point):
    try:
        found = model.project_to_face(face, point)
    except (GeometryError, ArithmeticError, TypeError, ValueError) as error:    # a refusal, whatever the mutation
        return ("refused", type(error).__name__, str(error))
    return ("ok", np.asarray(found[0]).tobytes(), tuple(map(float, found[1])), float(found[2]))


class _Observer:
    """What a walk lets an outside observer see: the engine's operation count at every boundary test and clearance
    test of the walk (each walk's whole charge history after the setup), and the setups it replayed. A replay is seen
    from outside: ``recording`` runs a profile hook (restored afterwards) that notes a COMPLETED call of the original
    ``_replay_charges`` that RETURNED ``True`` to the original ``AngularLoop._setup_replay``, as ``("charge", count)``
    (a replayed setup is one charge of the proof's ``count``). No guarded name of the production module is replaced
    to observe, so the walk takes exactly the routes it takes unobserved, and an attempt that returned ``False`` is
    never noted. No frame is kept."""

    def __init__(self):
        self.events = []

    def walk(self):
        return tuple(event for event in self.events if event[0] != "charge")

    @contextlib.contextmanager
    def recording(self):
        previous = sys.getprofile()
        events = self.events

        def hook(frame, event, arg):
            if previous is not None:
                previous(frame, event, arg)
            if event == "return" and arg is True and frame.f_code is _REPLAY_CODE:
                caller = frame.f_back
                if caller is not None and caller.f_code is _REPLAY_CALLER:
                    events.append(("charge", frame.f_locals["count"]))

        sys.setprofile(hook)
        try:
            yield
        finally:
            sys.setprofile(previous)


def _observe(monkeypatch):
    """An observer of the walk's boundary and clearance tests. ``AngularLoop._on_boundary`` and ``_clear`` are not
    part of the setup replay (``_setup_dependencies`` does not name them), so wrapping them leaves every guard
    of the replay untouched; ``_replay_charges`` itself is never wrapped here."""
    observer = _Observer()
    for name in ("_on_boundary", "_clear"):
        def make(name, original):
            def wrapper(self, engine, *args, **kwargs):
                observer.events.append((name, engine.operations, engine._pi is not None))
                return original(self, engine, *args, **kwargs)
            return wrapper
        monkeypatch.setattr(al.AngularLoop, name, make(name, getattr(al.AngularLoop, name)))
    return observer


def _run(model, face, point, observer):
    observer.events.clear()
    with observer.recording():
        outcome = _outcome(model, face, point)
    return outcome, observer.walk()


def _proof(model):
    held = model._material_domain_cache.get(SLOT)
    return None if held is None else held[3][0]


def _replayed(observer, proof):
    """Whether the walk just run replayed ``proof``'s setup (its whole operation count, charged once)."""
    return proof is not None and ("charge", proof.count) in observer.events


def _walked(observer):
    return bool(observer.walk())


def _counting(monkeypatch):
    built = []
    original = ma.MaterialDomain.from_model.__func__

    def counted(cls, model, face_id):
        domain = original(cls, model, face_id)
        built.append(domain)
        return domain

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(counted))
    return built


class _RollBack(Exception):
    pass


def _prime(model, face, observer, point=None):
    """One cold projection: it keeps the proof of its own setup."""
    point = _points()[0] if point is None else point
    result = _run(model, face, point, observer)
    proof = _proof(model)
    assert isinstance(proof, al._SetupProof) and not _replayed(observer, proof)
    return result, proof


@pytest.mark.parametrize("shape", [dict(), dict(bottom=2), dict(bottom=2, top=2)])
def test_repeated_projections_build_fresh_domains_and_replay_the_setup_bit_for_bit(monkeypatch, shape):
    observer = _observe(monkeypatch)
    cold = []
    for point in _points():
        model, face = _model(**shape)                    # a fresh model: every projection is a cold walk
        cold.append(_run(model, face, point, observer))
        assert not _replayed(observer, _proof(model))
    model, face = _model(**shape)
    built = _counting(monkeypatch)
    warm, replayed, first = [], [], None
    for point in _points():
        warm.append(_run(model, face, point, observer))
        proof = _proof(model)
        first = first or proof
        assert proof is first                            # a replay keeps the proof it replayed
        replayed.append((_walked(observer), _replayed(observer, proof)))
    assert warm == cold                                  # bitwise points, uv and distances, refusals and the
    assert not replayed[0][1]                            # operations of every later visit
    assert all(done for walked, done in replayed[1:] if walked) and any(done for _, done in replayed[1:])
    assert len(built) >= len(_points()) and len({id(domain) for domain in built}) == len(built)   # never reused
    slot = model._material_domain_cache[SLOT][3]
    assert sum(domain._angular_setup_proof is slot for domain in built) >= len(_points())
    assert list(model._material_domain_cache) == [SLOT] and len(slot) == 1


def test_a_domain_is_never_served_twice():
    model, face = _model()
    one, two = model._material_domain(face), model._material_domain(face)
    assert one is not two and one._angular_setup_proof is two._angular_setup_proof is not None
    assert list(model._material_domain_cache) == [SLOT]


def test_many_points_replay_only_in_the_first_walk_of_a_fresh_domain(monkeypatch):
    observer = _observe(monkeypatch)
    points = np.asarray(_points())

    def many(model, face):
        try:
            found = model.project_to_face_many(face, points)
        except GeometryError as error:
            return ("refused", type(error).__name__, str(error))
        return tuple(np.asarray(part).tobytes() for part in found)

    cold_model, cold_face = _model()
    observer.events.clear()
    with observer.recording():
        cold_answer = many(cold_model, cold_face)
    cold = cold_answer, observer.walk()
    assert not any(event[0] == "charge" for event in observer.events)       # a fresh model has nothing to replay
    model, face = _model()
    _prime(model, face, observer)
    built = _counting(monkeypatch)
    observer.events.clear()
    with observer.recording():
        again_answer = many(model, face)
    again = again_answer, observer.walk()
    assert again == cold
    assert len(built) >= 1 and _replayed(observer, _proof(model))
    # A replay only ever opens a fresh walk on a freshly bound loop: never more of them than domains built.
    assert 1 <= sum(event == ("charge", _proof(model).count) for event in observer.events) <= len(built)


def test_one_slot_serves_the_most_recent_face_and_a_mismatch_is_walked_cold(monkeypatch):
    observer = _observe(monkeypatch)
    model, first = _model()
    second = _patch(model, first=2.0, last=3.0)
    point = _points()[0]
    reference = {}
    for name, face_shape in (("first", dict()), ("second", dict(first=2.0, last=3.0))):
        other = GeometryModel()
        face = _patch(other, **face_shape)
        reference[name] = _run(other, face, point, observer)
    _, proof_one = _prime(model, first, observer)
    assert _run(model, first, point, observer) == reference["first"] and _replayed(observer, proof_one)
    assert _run(model, second, point, observer) == reference["second"]      # another loop: proved unequal, walked cold
    proof_two = _proof(model)
    assert proof_two is not proof_one and not _replayed(observer, proof_one) and not _replayed(observer, proof_two)
    assert list(model._material_domain_cache) == [SLOT]                       # one entry, not one per face
    assert _run(model, second, point, observer) == reference["second"] and _replayed(observer, proof_two)
    assert _run(model, first, point, observer) == reference["first"] and not _replayed(observer, proof_two)
    assert _replayed(observer, _proof(model)) is False                        # re-captured, not replayed
    assert _run(model, first, point, observer) == reference["first"] and _replayed(observer, _proof(model))


def test_a_face_outside_the_shape_is_walked_cold_every_time_and_keeps_no_proof(monkeypatch):
    observer = _observe(monkeypatch)
    for shape in (dict(bottom=3, top=3), dict(bottom=3, top=2)):    # 6 and 5 EllipticArc edges
        model, face = _model(**shape)
        point = _points()[0]
        outcomes = [_run(model, face, point, observer) for _ in range(3)]
        assert outcomes[0] == outcomes[1] == outcomes[2]
        assert _proof(model) is None
        assert not any(event[0] == "charge" and event[1] > 1000 for event in observer.events)


def test_a_committed_edit_clears_the_slot_and_the_next_walk_is_cold_then_kept_again(monkeypatch):
    observer = _observe(monkeypatch)
    model, face = _model()
    point = _points()[1]
    _, proof = _prime(model, face, observer, point)
    model.add_point(9., 9., 9.)                                 # a committed edit elsewhere advances the revision
    reference_model, reference_face = _model()
    reference_model.add_point(9., 9., 9.)
    reference = _run(reference_model, reference_face, point, observer)
    assert _run(model, face, point, observer) == reference and not _replayed(observer, proof)
    renewed = _proof(model)
    assert renewed is not proof and not _replayed(observer, renewed)
    assert _run(model, face, point, observer) == reference and _replayed(observer, renewed)


def test_a_tag_changes_no_answer_and_still_replays(monkeypatch):
    observer = _observe(monkeypatch)
    model, face = _model()
    point = _points()[1]
    reference = _prime(model, face, observer, point)[0]
    edge = model.faces[face].loop[0].edge
    model.tag(EntityRef("edge", edge), "intersection_decomposition_seam")          # no revision bump
    assert _run(model, face, point, observer) == reference


def _signed_zero(model, face):
    edge = next(use.edge for use in model.faces[face].loop if type(model.edges[use.edge].curve) is EllipticArc)
    curve = model.edges[edge].curve
    object.__setattr__(curve, "center", (-0.0, curve.center[1], curve.center[2]))   # the same number, the other zero


def _bumped_sweep(model, face):
    edge = next(use.edge for use in model.faces[face].loop if type(model.edges[use.edge].curve) is EllipticArc)
    curve = model.edges[edge].curve
    object.__setattr__(curve, "sweep_angle", curve.sweep_angle * (1 - 2**-40))


def _reversal_source(model, face):
    held = [model.edges[use.edge].curve for use in model.faces[face].loop
            if type(model.edges[use.edge].curve) is EllipticArc]
    object.__setattr__(held[-1], "start_angle", held[-1].start_angle + 1e-3)


def _vertex_dtype(model, face):
    position = model.vertex_position(model.edges[model.faces[face].loop[0].edge].start)
    position.dtype = np.int64                            # read-only does not forbid this; no revision bump


@pytest.mark.parametrize("mutate", [_signed_zero, _bumped_sweep, _reversal_source, _vertex_dtype])
def test_a_stored_field_changed_in_place_is_never_answered_from_the_proof(monkeypatch, mutate):
    observer = _observe(monkeypatch)
    point = _points()[1]
    model, face = _model()
    _, proof = _prime(model, face, observer, point)
    mutate(model, face)
    reference_model, reference_face = _model()
    mutate(reference_model, reference_face)
    reference = _run(reference_model, reference_face, point, observer)
    assert _run(model, face, point, observer) == reference
    assert not _replayed(observer, proof)                # the mutated storage is another proof
    again = _run(model, face, point, observer)
    assert again == reference


def test_a_replaced_setup_helper_disables_capture_and_replay(monkeypatch):
    observer = _observe(monkeypatch)
    point = _points()[1]
    reference_model, reference_face = _model()
    reference = _run(reference_model, reference_face, point, observer)
    calls = []
    original = al._whole_turns

    def counting(engine, chart, gap):
        calls.append(None)
        return original(engine, chart, gap)

    monkeypatch.setattr(al, "_whole_turns", counting)
    model, face = _model()
    counts = []
    for _ in range(3):
        calls.clear()
        assert _run(model, face, point, observer) == reference
        counts.append(len(calls))
    assert counts[0] > 0 and counts[0] == counts[1] == counts[2]          # every walk ran its own setup
    assert _proof(model) is None
    assert not any(event[0] == "charge" and event[1] > 1000 for event in observer.events)


@pytest.mark.parametrize("variant", ["wrapper", "shifted", "refusing"])
def test_a_replaced_curve_method_is_never_hidden_by_the_proof(monkeypatch, variant):
    """``EllipticArc.evaluate`` publishes the points a span encloses and may refuse or change them: once it is replaced
    the primed model walks cold, as a model that never held a proof does, with its answer, refusal and operations,
    and keeps (captures) no proof."""
    observer = _observe(monkeypatch)
    point = _points()[1]
    model, face = _model()
    _, proof = _prime(model, face, observer, point)
    reference_model, reference_face = _model()             # both models are built by the original method
    original = EllipticArc.evaluate

    def replacement(self, parameters):
        if variant == "refusing":
            raise GeometryError("evaluate refused")
        published = np.array(original(self, parameters), dtype=float)
        if variant == "shifted":
            published[..., 0] += 2.0 ** -30
        return published

    with monkeypatch.context() as scope:                   # scoped: the fixture's and the observer's patches stay
        scope.setattr(EllipticArc, "evaluate", replacement)
        assert not al._setup_native()                      # the gate itself sees the replaced method
        reference = _run(reference_model, reference_face, point, observer)
        assert not any(event[0] == "charge" for event in observer.events) and _proof(reference_model) is None
        assert _run(model, face, point, observer) == reference
        assert not _replayed(observer, proof) and _proof(model) is proof       # nothing replayed, nothing captured
        assert _run(model, face, point, observer) == reference and not _replayed(observer, proof)
    assert al._setup_native()                              # the original method is back


def test_a_replaced_replay_function_disables_capture_and_replay(monkeypatch):
    """The charge replay is guarded in every case: a wrapped ``_replay_charges`` (which would count, or change, the
    charges) makes the setup walk cold, with the cold walk's answer and operations."""
    observer = _observe(monkeypatch)
    point = _points()[1]
    reference_model, reference_face = _model()
    reference = _run(reference_model, reference_face, point, observer)
    model, face = _model()
    _, proof = _prime(model, face, observer, point)
    original = al._replay_charges
    calls = []

    def counting(engine, count):
        calls.append(count)
        return original(engine, count)

    monkeypatch.setattr(al, "_replay_charges", counting)
    assert not al._setup_native()
    assert _run(model, face, point, observer) == reference
    assert not _replayed(observer, proof) and _proof(model) is proof
    other, other_face = _model()
    assert _run(other, other_face, point, observer) == reference and _proof(other) is None


def test_a_domain_built_by_a_change_hook_gets_no_slot():
    model, face = _model()
    seen = []
    model.add_change_hook(lambda change: seen.append(model._material_domain(face)._angular_setup_proof))
    model.add_point(9., 9., 9.)
    assert seen and all(proof is None for proof in seen) and SLOT not in model._material_domain_cache


@pytest.mark.parametrize("ambient", ["diagnostics", "station_error"])
def test_an_ambient_context_is_walked_cold_and_keeps_no_proof(monkeypatch, ambient):
    observer = _observe(monkeypatch)
    point = _points()[1]
    model, face = _model()
    _, proof = _prime(model, face, observer, point)
    reference_model, reference_face = _model()

    def inside(action):
        if ambient == "diagnostics":
            with collect_runtime_diagnostics():
                return action()
        token = al._STATION_ERROR.set(al.exact(0))
        try:
            return action()
        finally:
            al._STATION_ERROR.reset(token)

    reference = inside(lambda: _run(reference_model, reference_face, point, observer))
    assert inside(lambda: _run(model, face, point, observer)) == reference
    assert not _replayed(observer, proof) and _proof(model) is proof     # nothing replayed, nothing replaced


def _direct(model, face, uv, **options):
    """One direct walk on a freshly bound loop of a fresh domain (the model's slot attached), with its polls."""
    domain = model._material_domain(face)
    chart = domain._stored_angular_chart()
    bound = al.AngularLoop.bind(chart, domain.boundaries[0])
    slot = domain._angular_setup_proof
    if slot is not None:
        al.attach_setup_slot(bound, slot, 0)
    polls = []
    try:
        verdict = ("ok", bound.classify(uv, model.tolerance.length, check=lambda: polls.append(None), **options))
    except GeometryError as error:
        verdict = ("refused", type(error).__name__, str(error))
    return verdict, len(polls)


@pytest.mark.parametrize("options", [dict(), dict(projected=True)])
def test_a_walk_with_a_poll_or_a_projected_walk_runs_the_original_setup(monkeypatch, options):
    observer = _observe(monkeypatch)
    uv = (0.12, 0.5)
    reference_model, reference_face = _model()
    reference = _direct(reference_model, reference_face, uv, **options)
    model, face = _model()
    _, proof = _prime(model, face, observer)
    observer.events.clear()
    with observer.recording():
        direct = _direct(model, face, uv, **options)
    assert direct == reference                                         # same verdict, same number of polls
    assert not _replayed(observer, proof) and _proof(model) is proof
    assert reference[1] > 0 or reference[0][0] == "refused"


def test_a_loop_the_walk_is_not_fresh_on_is_never_replayed(monkeypatch):
    observer = _observe(monkeypatch)
    model, face = _model()
    _, proof = _prime(model, face, observer)
    domain = model._material_domain(face)
    chart = domain._stored_angular_chart()
    bound = al.AngularLoop.bind(chart, domain.boundaries[0])
    al.attach_setup_slot(bound, domain._angular_setup_proof, 0)
    observer.events.clear()
    with observer.recording():
        bound.classify((0.12, 0.5), model.tolerance.length)       # the first walk replays
    assert _replayed(observer, proof)
    observer.events.clear()
    with observer.recording():
        bound.classify((0.31, 0.45), model.tolerance.length)      # a warm loop: its memos are not fresh
    assert not _replayed(observer, proof)


def _setup_budgets(monkeypatch, observer):
    """``(model, face, proof, entry)``: a primed model, and the operations a walk's engine has when its setup ends
    (the first boundary test of a cold walk of ``_points()[0]``)."""
    model, face = _model()
    (outcome, walk), proof = _prime(model, face, observer)
    assert walk
    return model, face, proof, walk[0][1]


def test_the_replay_fits_the_operation_limit_exactly(monkeypatch):
    observer = _observe(monkeypatch)
    model, face, proof, entry = _setup_budgets(monkeypatch, observer)
    point = _points()[0]
    for limit, fits in ((entry + 1, True), (entry, True), (entry - 1, False)):
        reference_model, reference_face = _model()         # built before the budget is tightened
        with monkeypatch.context() as scope:               # scoped: the fixture's and the observer's patches stay
            scope.setattr(ep, "_MAX_OPERATIONS", limit)
            reference = _run(reference_model, reference_face, point, observer)
            assert not any(event[0] == "charge" for event in observer.events)   # a cold walk replays nothing
            assert _run(model, face, point, observer) == reference       # a refusal falls at the same operation
            assert _replayed(observer, proof) is fits                     # a replay that did not fit is not one


def test_the_replay_stops_below_the_renewal_cutoff(monkeypatch):
    observer = _observe(monkeypatch)
    model, face, proof, entry = _setup_budgets(monkeypatch, observer)
    point = _points()[0]
    for cutoff, fits in ((entry, True), (entry - 1, False), (0, False)):
        reference_model, reference_face = _model()         # built before the cutoff is lowered
        with monkeypatch.context() as scope:
            scope.setattr(al, "_RENEW_OPERATIONS", cutoff)
            reference = _run(reference_model, reference_face, point, observer)
            assert not any(event[0] == "charge" for event in observer.events)   # a cold walk replays nothing
            assert _run(model, face, point, observer) == reference
            assert _replayed(observer, proof) is fits


def test_an_open_transaction_builds_domains_without_the_slot():
    model, face = _model()
    model._material_domain(face)
    with model.transaction():
        inside = model._material_domain(face)
        assert inside._angular_setup_proof is None
        assert model._material_domain(face) is not inside


def test_a_rolled_back_edit_leaves_projections_unchanged(monkeypatch):
    observer = _observe(monkeypatch)
    model, face = _model()
    before = [_run(model, face, point, observer) for point in _points()]
    with pytest.raises(_RollBack):
        with model.transaction():
            model.add_point(9., 9., 9.)
            observer.events.clear()
            with observer.recording():
                assert [_outcome(model, face, point) for point in _points()]    # answered inside the open edit
            assert not any(event[0] == "charge" for event in observer.events)   # no slot inside an open edit
            raise _RollBack
    assert not any(isinstance(key, tuple) for key in model._material_domain_cache)
    after = [_run(model, face, point, observer) for point in _points()]
    assert after == before


def test_a_domain_built_while_another_edit_ran_and_rolled_back_gets_no_slot(monkeypatch):
    model, face = _model()
    original = ma.MaterialDomain.from_model.__func__
    built = []

    def during_an_edit(cls, owner, face_id):
        if built:
            return original(cls, owner, face_id)
        built.append(None)
        try:
            with owner.transaction():
                owner.add_point(9., 9., 9.)
                built[0] = original(cls, owner, face_id)
                raise _RollBack
        except _RollBack:
            return built[0]

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(during_an_edit))
    revision = model.revision
    poisoned = model._material_domain(face)
    assert poisoned is built[0] and model.revision == revision
    assert poisoned._angular_setup_proof is None and SLOT not in model._material_domain_cache
    assert model._material_domain(face) is not poisoned


def test_a_refused_build_attaches_nothing(monkeypatch):
    model, face = _model()

    def refuse(cls, owner, face_id):
        raise GeometryError("refused")

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(refuse))
    for _ in range(2):
        with pytest.raises(GeometryError, match="refused"):
            model._material_domain(face)
    assert not model._material_domain_cache
    monkeypatch.undo()
    assert model._material_domain(face)._angular_setup_proof is not None


def test_an_r4_context_never_attaches_the_slot():
    from anygeometry.r4_trim_membership import experimental_trim_membership

    model, face = _model()
    with experimental_trim_membership():
        try:
            inside = model._material_domain(face)
        except Exception:
            inside = None
    assert inside is None or inside._angular_setup_proof is None
    assert SLOT not in model._material_domain_cache


def test_the_proof_holds_only_immutable_data():
    model, face = _model(bottom=2)
    _outcome(model, face, _points()[0])
    proof = _proof(model)
    assert isinstance(proof, al._SetupProof)
    assert al._frozen_value((proof.key, proof.seam, proof.base, proof.alias, proof.ends, proof.closed))
    assert isinstance(proof.count, int) and proof.count > 0


def test_readers_sharing_a_model_match_cold_walks_on_same_and_different_faces():
    """A proof may be replaced between two reads. A reader can always walk cold with its own spans."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier

    model, first = _model()
    second = _patch(model, first=2., last=3.)
    points = _points()[::4]
    methods = {al.AngularLoop._on_boundary.__code__, al.AngularLoop._clear.__code__}

    def project(owner, face, point):
        # sys.setprofile is local to this reader. Record the work without replacing any arithmetic helper.
        events = []

        def observe(frame, event, arg):
            if event == "call" and frame.f_code in methods:
                engine = frame.f_locals["engine"]
                events.append((frame.f_code.co_name, engine.level, engine.operations, engine._pi is not None))

        previous = sys.getprofile()
        sys.setprofile(observe)
        try:
            result = _outcome(owner, face, point)
        finally:
            sys.setprofile(previous)
        assert result[0] == "ok" and events
        return result[1], np.asarray((*result[2], result[3])).tobytes(), events

    expected = {}
    for face, shape in ((first, {}), (second, {"first": 2., "last": 3.})):
        for index, point in enumerate(points):
            fresh, fid = _model(**shape)
            expected[face, index] = project(fresh, fid, point)

    assert project(model, first, points[0]) == expected[first, 0]
    assert isinstance(_proof(model), al._SetupProof)
    ready = Barrier(2, timeout=30)

    def reader(other):
        for i, face in enumerate((first, other, second, first, other, first)):
            index = (i + int(other == second)) % len(points)
            ready.wait()
            assert project(model, face, points[index]) == expected[face, index]

    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [pool.submit(reader, face) for face in (first, second)]
        for job in jobs:
            job.result()

    assert project(model, first, points[1]) == expected[first, 1]
    assert list(model._material_domain_cache) == [SLOT]
