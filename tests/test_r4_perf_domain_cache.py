"""Default-route projection reuses a face's material domain only while nothing it reads can change."""

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, GeometryModel
from anygeometry import material_arrangement as ma
from anygeometry.generators import cone as make_cone, cylinder as make_cylinder
from anygeometry.r4_trim_membership import experimental_trim_membership


def _counting(monkeypatch):
    calls = []
    original = ma.MaterialDomain.from_model.__func__

    def counted(cls, model, face_id):
        calls.append(face_id)
        return original(cls, model, face_id)

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(counted))
    return calls


def _points():
    return np.random.default_rng(3).uniform(-1.5, 1.5, (6, 3))


def test_the_domain_is_built_once_per_face_and_answers_are_unchanged(monkeypatch):
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = sorted(model.faces)[0]
    fresh = [make_cone(.5, 1.5, 3., circumferential_segments=8).project_to_face(face, p) for p in _points()]
    calls = _counting(monkeypatch)
    again = [model.project_to_face(face, p) for p in _points()]
    assert len(calls) == 1
    for a, b in zip(fresh, again):
        assert np.array_equal(a[0], b[0]) and a[1] == b[1] and a[2] == b[2]


def test_a_committed_edit_or_a_seam_tag_rebuilds_the_domain(monkeypatch):
    model = make_cylinder(1., 3., circumferential_segments=8)
    face = sorted(model.faces)[0]
    point = _points()[0]
    model.project_to_face(face, point)
    model.project_to_face(face, point)
    calls = _counting(monkeypatch)
    model.project_to_face(face, point)
    assert calls == []
    edge = model.faces[face].loop[0].edge
    model.tag(EntityRef("edge", edge), "intersection_decomposition_seam")     # no revision bump
    model.project_to_face(face, point)
    assert len(calls) == 1
    model.project_to_face(face, point)
    assert len(calls) == 1
    vertex = model.edges[edge].start
    x, y, z = model.vertex_position(vertex)
    model.move_point(vertex, x, y, z + 1e-3)                                    # revision bump
    try:
        model._material_domain(face)            # the edited face may now refuse; it must not reuse the old domain
    except GeometryError:
        pass
    assert len(calls) == 2


def test_an_active_r4_context_never_uses_the_cache():
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = sorted(model.faces)[0]
    model._material_domain(face)
    first = model._material_domain(face)
    assert model._material_domain(face) is first
    with experimental_trim_membership():
        try:
            inside = model._material_domain(face)
        except Exception:
            inside = None
    assert inside is not first


def test_the_sector_incidence_opt_in_never_uses_the_cache():
    # The opt-in makes the input range stricter (a nonzero coordinate below 2**-64): a kept domain answered where a
    # fresh model refuses.
    import math
    from anygeometry import Cylinder
    from anygeometry.r4_legacy_plane_cylinder import experimental_sector_endpoint_incidence

    def outcome(model, face):
        try:
            return model.project_to_face(face, at(.9, 1.))[0].tobytes()
        except GeometryError as error:
            return str(error)

    def at(angle, level):
        return 1e-30+math.cos(angle), math.sin(angle), level

    def panel():
        model, first, last = GeometryModel(), .3, 1.4
        middle = (first+last)/2
        low = model.add_points([at(angle, .5) for angle in (first, middle, last)])
        high = model.add_points([at(angle, 1.5) for angle in (first, middle, last)])
        loop = [model.add_arc(*low), model.add_line(low[2], high[2]), model.add_arc(*high[::-1]),
                model.add_line(high[0], low[0])]
        seam = middle-math.pi
        return model, model.add_face(loop, surface=Cylinder(
            (1e-30, 0., 0.), (0., 0., 1.), (math.cos(seam), math.sin(seam), 0.), 1., 2.))

    model, face = panel()
    answer = outcome(model, face)
    assert type(answer) is bytes and face in model._material_domain_cache
    with experimental_sector_endpoint_incidence():
        assert outcome(model, face) == outcome(*panel())
        assert "input_range" in outcome(model, face)
    assert outcome(model, face) == answer


def test_the_pruned_boundary_search_returns_the_loop_order_winner():
    for model in (make_cone(.5, 1.5, 3., circumferential_segments=8), make_cylinder(1., 3., circumferential_segments=5)):
        points = np.random.default_rng(11).uniform(-3., 3., (40, 3))
        for face_id in sorted(model.faces):
            face = model.faces[face_id]
            for point in points:
                best = None
                for loop in (face.loop,) + face.holes:
                    for item in loop:
                        candidate, _t, distance = model.closest_edge_point(item.edge, point)
                        if best is None or distance < best[0]:
                            best = (distance, candidate)
                assert np.array_equal(model._closest_face_boundary_point(face_id, point), best[1])


def _golden_reference(model, edge_id, point):
    """The arc golden-section search with every evaluation through ``sample_arc`` (R4 tip 04f3774)."""
    from anygeometry.curves import sample_arc
    frame = model.arc_frame(edge_id)
    target = np.asarray(point, dtype=float)
    parameters = np.linspace(0.0, 1.0, 65)
    index = int(np.argmin(np.linalg.norm(sample_arc(frame, parameters)-target, axis=1)))
    lower, upper = float(parameters[max(0, index-1)]), float(parameters[min(64, index+1)])
    ratio = 0.5*(np.sqrt(5.0)-1.0)
    first, second = upper-ratio*(upper-lower), lower+ratio*(upper-lower)

    def objective(parameter):
        offset = sample_arc(frame, np.asarray([parameter]))[0]-target
        return float(offset @ offset)

    first_value, second_value = objective(first), objective(second)
    for _ in range(48):
        if first_value <= second_value:
            upper, second, second_value = second, first, first_value
            first = upper-ratio*(upper-lower)
            first_value = objective(first)
        else:
            lower, first, first_value = first, second, second_value
            second = lower+ratio*(upper-lower)
            second_value = objective(second)
    parameter = 0.5*(lower+upper)
    made = sample_arc(frame, np.asarray([parameter]))[0]
    return made, parameter, float(np.linalg.norm(made-target))


def test_the_arc_search_evaluates_on_floats_with_the_same_bits(monkeypatch):
    from anygeometry import model as model_module
    from anygeometry.curves import Arc
    model = make_cone(.5, 1.5, 3., circumferential_segments=5)
    arcs = [edge_id for edge_id, edge in sorted(model.edges.items()) if isinstance(edge.curve, Arc)]
    points = np.vstack([np.random.default_rng(5).uniform(-3., 3., (30, 3)),
                        np.random.default_rng(6).uniform(-1e-3, 1e-3, (5, 3)) + model.arc_frame(arcs[0]).center])
    for edge_id in arcs:
        for point in points:
            made, parameter, distance = model.closest_edge_point(edge_id, point)
            reference = _golden_reference(model, edge_id, point)
            assert np.array_equal(made, reference[0]) and parameter == reference[1] and distance == reference[2]
    calls = []
    original = model_module.sample_arc
    monkeypatch.setattr(model_module, "sample_arc", lambda *args: calls.append(1) or original(*args))
    model.closest_edge_point(arcs[0], points[0])
    assert len(calls) <= 2                       # the 65-point grid and the returned point only


def test_an_arc_whose_sweep_cannot_hold_the_nearest_point_is_not_searched(monkeypatch):
    from anygeometry.curves import Arc
    model = make_cylinder(1., 3., circumferential_segments=8)
    face_id = sorted(model.faces)[0]
    support = model.faces[face_id].parameterization or model.faces[face_id].surface
    # 30 degrees before the face's sweep, just above the start cap: the full cap circle
    # (0.2 away) is nearer than the start ruling (~0.52), its swept arc (>= ~0.55) is not.
    angle = support.start_angle - (np.pi/6 if support.sweep_angle > 0 else -np.pi/6)
    radial = np.cos(angle)*support.radial_direction + np.sin(angle)*support.circumferential_direction
    point = support.origin + radial + 0.2*support.axis
    searched = []
    original = type(model).closest_edge_point

    def counted(self, edge_id, target):
        searched.append(isinstance(self.edges[edge_id].curve, Arc))
        return original(self, edge_id, target)

    monkeypatch.setattr(type(model), "closest_edge_point", counted)
    found = model._closest_face_boundary_point(face_id, point)
    assert not any(searched)
    monkeypatch.undo()
    best = None
    for item in model.faces[face_id].loop:
        candidate, _t, distance = model.closest_edge_point(item.edge, point)
        if best is None or distance < best[0]:
            best = (distance, candidate)
    assert np.array_equal(found, best[1])


def test_the_pruned_boundary_search_near_caps_and_vertices_returns_the_loop_order_winner():
    for model in (make_cone(.5, 1.5, 3., circumferential_segments=7), make_cylinder(1., 3., circumferential_segments=6)):
        rng = np.random.default_rng(12)
        vertices = np.array([model.vertex_position(v) for v in sorted(model.vertices)])
        points = np.vstack([vertices[rng.integers(len(vertices), size=60)] + rng.normal(scale=scale, size=(60, 3))
                            for scale in (1e-9, 1e-4, 0.05, 0.5)])
        for face_id in sorted(model.faces):
            face = model.faces[face_id]
            for point in points:
                best = None
                for item in face.loop:
                    candidate, _t, distance = model.closest_edge_point(item.edge, point)
                    if best is None or distance < best[0]:
                        best = (distance, candidate)
                assert np.array_equal(model._closest_face_boundary_point(face_id, point), best[1])


def _native_partial_loop(model, face_id):
    from anygeometry.r4_native_partial_trim import NativePartialLoop
    certificate = model._material_domain(face_id)._partial_trim_certificate()
    assert isinstance(certificate, NativePartialLoop)
    return certificate


def _verdict(certificate, uv, tolerance):
    try:
        return certificate.contains(tolerance, uv=uv, boundary=False), certificate.contains(tolerance, uv=uv)
    except GeometryError as error:
        return type(error).__name__, str(error)


def test_a_foot_on_a_native_ruling_needs_one_ruling_distance(monkeypatch):
    from anygeometry import r4_native_partial_trim as npt
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    certificate = _native_partial_loop(model, sorted(model.faces)[0])
    calls = []
    original = npt._segment_squared
    monkeypatch.setattr(npt, "_segment_squared", lambda *args: calls.append(1) or original(*args))
    assert certificate.contains(model.tolerance.length, uv=(0.0, 0.4), boundary=False) is False
    assert certificate.contains(model.tolerance.length, uv=(0.0, 0.4)) is True
    assert len(calls) == 2                          # one ruling per call, not both


def test_the_lazy_band_check_gives_the_complete_verdict():
    from dataclasses import replace
    for model in (make_cone(.5, 1.5, 3., circumferential_segments=8), make_cone(1., .2, 2., circumferential_segments=3)):
        tolerance = model.tolerance.length
        for face_id in sorted(model.faces):
            certificate = _native_partial_loop(model, face_id)
            assert certificate.rulings_divisible
            complete = replace(certificate, rulings_divisible=False)
            rng = np.random.default_rng(face_id)
            points = [*rng.uniform(-.2, 1.2, (40, 2)), (0, 0), (1, 1), (0, 1), (1, 0), (0, .5), (1, .5), (.5, 0), (.5, 1),
                      (1e-12, .5), (-1e-12, .5), (1+1e-12, .3), (.3, -1e-10), (.3, 1+1e-9), (-.3, .5), (2.5, .5)]
            for uv in points:
                assert _verdict(certificate, tuple(map(float, uv)), tolerance) == _verdict(complete, tuple(map(float, uv)), tolerance)


# Codex review of the merged branch (2def30b): H1, H2, M1, M2, M3.


def test_a_vertex_array_changed_in_place_is_not_answered_from_the_cache():
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
    point = model.face_point(face, .5, .5)
    model.project_to_face(face, point)
    position = model.vertex_position(model.edges[model.faces[face].loop[0].edge].start)
    position.dtype = np.int64                     # read-only does not forbid this; no revision bump
    with pytest.raises(GeometryError, match="input_range"):
        model.project_to_face(face, point)


class _RollBack(Exception):
    pass


def test_a_domain_built_while_another_edit_ran_and_rolled_back_is_not_kept(monkeypatch):
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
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
    assert model._material_domain(face) is not poisoned


def test_an_underflow_raised_by_numpy_in_the_arc_objective_still_raises():
    model = GeometryModel()
    edge = model.add_arc(model.add_point(5, 0, 0), model.add_point(3, 4, 8e-306), model.add_point(0, 5, 1e-305))
    model.arc_frame(edge)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        model.closest_edge_point(edge, (5, .06, 1))


def test_an_underflow_raised_by_an_arc_that_cannot_win_still_raises():
    model = make_cylinder(1., 3., circumferential_segments=8)
    face = min(model.faces)
    with np.errstate(under="raise"), pytest.raises(FloatingPointError):
        model.project_to_face(face, (-1, 1e-160, .5))


def test_a_model_with_a_reused_domain_still_qualifies_for_planning():
    from anygeometry._planning_executor import freeze_model
    from anygeometry._planning_model_state import clone_for_planning

    model = make_cylinder(1., 3., circumferential_segments=8)
    face = min(model.faces)
    model.project_to_face(face, model.face_point(face, .5, .5))
    assert model._material_domain_cache
    freeze_model(model)
    clone_for_planning(model)


# Codex re-review (0fae4ab): arc-frame arrays, a transaction before the build token, token cleanup.


def test_an_arc_frame_changed_in_place_is_not_answered_from_the_cache():
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
    point = model.face_point(face, .5, .5)
    model.project_to_face(face, point)
    arc = next(use.edge for use in model.faces[face].loop if type(model.edges[use.edge].curve).__name__ == "Arc")
    model.arc_frame(arc).center.dtype = np.int64
    with pytest.raises(GeometryError):
        model.project_to_face(face, point)


class _Cache(dict):
    """A domain cache that runs ``before`` once, just before a build token is stored or removed."""

    before_store = before_remove = None

    def _fire(self, name, key):
        action = getattr(self, name)
        if action is not None and isinstance(key, tuple):
            setattr(self, name, None)
            action()

    def __setitem__(self, key, value):
        self._fire("before_store", key)
        super().__setitem__(key, value)

    def __delitem__(self, key):
        self._fire("before_remove", key)
        super().__delitem__(key)

    def pop(self, key, *default):
        self._fire("before_remove", key)
        return super().pop(key, *default)


def test_a_transaction_that_begins_before_the_build_token_prevents_reuse(monkeypatch):
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
    model._material_domain_cache = cache = _Cache()
    edit = model.transaction()
    cache.before_store = edit.__enter__           # another caller's edit is open for the whole build
    original = ma.MaterialDomain.from_model.__func__

    def then_roll_back(cls, owner, face_id):
        domain = original(cls, owner, face_id)
        edit.__exit__(_RollBack, _RollBack(), None)
        return domain

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(then_roll_back))
    poisoned = model._material_domain(face)
    monkeypatch.undo()
    assert cache.before_store is None
    assert model._material_domain(face) is not poisoned


def test_a_transaction_during_token_cleanup_raises_nothing():
    model = make_cylinder(1., 3., circumferential_segments=8)
    face = min(model.faces)
    model._material_domain_cache = cache = _Cache()

    def empty_transaction():
        with model.transaction():
            pass

    cache.before_remove = empty_transaction
    assert model._material_domain(face) is not None
    assert cache.before_remove is None


# Codex round 3 (86e83b7): another caller changes the model right after the domain was built.


def _after_the_build(monkeypatch, action):
    original = ma.MaterialDomain.from_model.__func__
    built = []

    def then_act(cls, owner, face_id):
        domain = original(cls, owner, face_id)
        if not built:
            built.append(domain)
            action()
        return domain

    monkeypatch.setattr(ma.MaterialDomain, "from_model", classmethod(then_act))
    return built


def test_an_array_changed_right_after_the_build_is_not_answered_from_the_cache(monkeypatch):
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
    point = model.face_point(face, .5, .5)
    model.project_to_face(face, point)
    model._material_domain_cache.clear()
    position = model.vertex_position(model.edges[model.faces[face].loop[0].edge].start)

    def change():
        position.dtype = np.int64

    built = _after_the_build(monkeypatch, change)
    model._material_domain(face)
    assert built
    with pytest.raises(GeometryError, match="input_range"):
        model.project_to_face(face, point)


def test_an_edge_split_right_after_the_build_raises_nothing(monkeypatch):
    model = make_cone(.5, 1.5, 3., circumferential_segments=8)
    face = min(model.faces)
    model._material_domain(face)
    model._material_domain_cache.clear()
    edge = model.faces[face].loop[0].edge
    built = _after_the_build(monkeypatch, lambda: model.split_edge(edge))
    assert model._material_domain(face) is built[0]
    assert edge not in model.edges
