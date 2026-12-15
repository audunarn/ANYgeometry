"""Default-route projection reuses a face's material domain only while nothing it reads can change."""

import numpy as np

from anygeometry import EntityRef, GeometryError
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
    calls = _counting(monkeypatch)
    model.project_to_face(face, point)
    assert calls == []
    edge = model.faces[face].loop[0].edge
    model.tag(EntityRef("edge", edge), "intersection_decomposition_seam")     # no revision bump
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
    first = model._material_domain(face)
    assert model._material_domain(face) is first
    with experimental_trim_membership():
        try:
            inside = model._material_domain(face)
        except Exception:
            inside = None
    assert inside is not first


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
