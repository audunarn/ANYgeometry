"""Bounded Coons inversion and contacts at the two ends of a straight edge."""

import numpy as np
import pytest

from anygeometry import GeometryModel, OrientedEdge, Plane
from anygeometry.intersections import IntersectionKind, query_intersection
from anygeometry.predicates import DEFAULT_INTERSECTION_QUALIFICATION_POLICY


def _patch(model):
    a, b, c, d = model.add_points(((1., 1., 0.), (2., 1., 0.), (2., 2., 0.), (1., 2., 0.)))
    loop = tuple(OrientedEdge(model.add_line(i, j), True)
                 for i, j in ((a, b), (b, c), (c, d), (d, a)))
    face = model.add_face_from_loop(
        loop, (0, 1, 2, 3), surface=Plane(np.array((1., 1., 0.)),
                                        np.array((1., 0., 0.)), np.array((0., 1., 0.))))
    model.move_point(c, 2., 2., .125)
    return face, a, c


@pytest.mark.parametrize("reverse", [False, True])
def test_corner_contact_survives_zero_signed_distance_refinement(reverse):
    model = GeometryModel()
    face, corner, _ = _patch(model)
    outside = model.add_point(0., 1., 0.)
    edge = model.add_line(corner, outside) if reverse else model.add_line(outside, corner)
    result = query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                qualification=DEFAULT_INTERSECTION_QUALIFICATION_POLICY)
    assert result.kind == IntersectionKind.TOUCH_POINT
    assert result.certificate.complete
    contact, = result.components
    assert contact.first_parameter == (0. if reverse else 1.,)
    assert contact.second_parameter == (0., 0.)
    assert contact.witnesses == ((1., 1., 0.),)
    assert contact.max_residual == 0.


def test_coplanar_extension_alone_is_not_contact():
    model = GeometryModel()
    face, _, _ = _patch(model)
    start, end = model.add_points(((-1., 1., 0.), (0., 1., 0.)))
    edge = model.add_line(start, end)
    result = query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                qualification=DEFAULT_INTERSECTION_QUALIFICATION_POLICY)
    assert result.kind == IntersectionKind.DISJOINT
    assert result.certificate.complete
    assert not result.components


@pytest.mark.parametrize("gap, expected", [(5.e-9, IntersectionKind.TOUCH_POINT),
                                           (2.e-8, IntersectionKind.DISJOINT)])
def test_corner_tolerance_on_an_outward_extension(gap, expected):
    model = GeometryModel()
    face, _, _ = _patch(model)
    start, end = model.add_points(((0., 1., 0.), (1. - gap, 1., 0.)))
    edge = model.add_line(start, end)
    # Use the minimum admitted number of intervals.
    from anygeometry import IntersectionQualificationPolicy
    result = query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                qualification=IntersectionQualificationPolicy(max_trace_segments=1))
    assert result.kind == expected
    assert result.certificate.complete
    if result.components:
        contact, = result.components
        assert contact.first_parameter == (1.,)
        assert contact.max_residual <= result.tolerance_used


@pytest.mark.parametrize("reverse", [False, True])
def test_shallow_crossing_near_endpoint_has_only_one_witness(reverse):
    # At y=1.5 the patch has z=(x-1)/16. The first point lies within
    # surface tolerance, but the line crosses strictly inside the edge.
    model = GeometryModel()
    face, _, _ = _patch(model)
    start, end = model.add_points(((1.25, 1.5, .015625 - 5.e-9),
                                   (1.75, 1.5, .046875 + .001)))
    edge = model.add_line(end, start) if reverse else model.add_line(start, end)
    result = query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                qualification=DEFAULT_INTERSECTION_QUALIFICATION_POLICY)
    assert result.kind == IntersectionKind.CROSS
    assert result.certificate.complete
    crossing, = result.components
    parameter = 5.e-9 / (.001 + 5.e-9)
    assert crossing.first_parameter[0] == pytest.approx(1. - parameter if reverse else parameter,
                                                        abs=1.e-9, rel=0.)


@pytest.mark.parametrize("corner, outside, uv", [
    ((2., 1., 0.), (3., 1., 0.), (1., 0.)),
    ((1., 2., 0.), (1., 3., 0.), (0., 1.)),
    ((2., 2., .125), (3., 2., .125), (1., 1.)),
])
def test_topology_coons_upper_and_right_corners_are_closed(corner, outside, uv):
    from anygeometry import IntersectionQualificationPolicy

    model = GeometryModel()
    face, _, _ = _patch(model)
    start = model.add_point(*outside)
    end = next(i for i in model.vertices if tuple(model.vertex_position(i)) == corner)
    edge = model.add_line(start, end)
    result = query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                qualification=IntersectionQualificationPolicy(max_trace_segments=1))
    assert result.kind == IntersectionKind.TOUCH_POINT
    assert result.certificate.complete
    contact, = result.components
    assert contact.witnesses == (corner,)
    assert contact.first_parameter == (1.,)
    assert contact.second_parameter == pytest.approx(uv, abs=np.finfo(float).eps, rel=0.)


def test_closed_side_endpoint_respects_trimmed_material():
    from anygeometry import IntersectionQualificationPolicy
    from anygeometry.operations import trim_face

    model = GeometryModel()
    face, _, _ = _patch(model)
    square = ((.25, .25), (.25, .75), (.75, .75), (.75, .25))
    vertices = model.add_points(model.face_point(face, *uv) for uv in square)
    hole = tuple(OrientedEdge(model.add_line(a, b), True)
                 for a, b in zip(vertices, vertices[1:] + vertices[:1]))
    trim_face(model, face, (hole,))

    def vertical(start):
        a, b = model.add_points((start, (start[0], start[1], 1.)))
        edge = model.add_line(a, b)
        return query_intersection(model, model.handle("edge", edge), model.handle("face", face),
                                  qualification=IntersectionQualificationPolicy(max_trace_segments=2))

    # Reversed approach, starting at the midpoint of the right side.
    side = vertical((2., 1.5, .0625))
    assert side.kind == IntersectionKind.TOUCH_POINT and side.certificate.complete
    contact, = side.components
    assert contact.first_parameter == (0.,)
    assert contact.witnesses == ((2., 1.5, .0625),)
    for point in ((1.5, 1.5, .03125), (2.00001, 1.5, .0625)):
        excluded = vertical(point)
        assert excluded.kind == IntersectionKind.DISJOINT and excluded.certificate.complete
        assert not excluded.components


def test_committed_patch_matches_full_iterations_bit_for_bit(monkeypatch):
    from anygeometry.surfaces import closest_uv

    model = GeometryModel()
    face, _, corner = _patch(model)

    class Reference:
        def evaluate(self, u, v):
            return model._topology_face_point(face, u, v)

    # Count the actual least-squares steps, including the unoptimized control.
    original = np.linalg.lstsq
    steps = []

    def counted(*args, **kwargs):
        steps.append(None)
        return original(*args, **kwargs)

    monkeypatch.setattr(np.linalg, "lstsq", counted)

    def compare(target):
        steps.clear()
        expected = closest_uv(Reference(), target)
        full = len(steps)
        steps.clear()
        actual = model.face_support_local_uv(face, target)
        assert np.asarray(actual).tobytes() == np.asarray(expected).tobytes()
        return full, len(steps)

    outside = (-1., 1., 0.)
    full, bounded = compare(outside)
    assert full == 30 and 0 < bounded < full
    for target in ((1., 1., -0.), (2., 2., .125), (1.25, 1.75, .03),
                   (1.4, -3., 0.), (8., 9., 1.), (0., 2.5, .25)):
        compare(target)
    with pytest.raises(RuntimeError, match="rollback"):
        with model.transaction():
            model.move_point(corner, 2., 2., .25)
            assert compare(outside) == (30, 30)
            raise RuntimeError("rollback")
    assert compare(outside) == (full, bounded)
    model.move_point(corner, 2., 2., .375)
    compare((2.5, 2.5, .5))


def test_public_inverse_keeps_evaluating_user_surface():
    from anygeometry.surfaces import closest_uv

    class Callback:
        calls = 0

        def evaluate(self, u, v):
            self.calls += 1
            if self.calls == 51:
                raise RuntimeError("cancelled")
            return np.array((u, v, 0.))

    with pytest.raises(RuntimeError, match="cancelled"):
        closest_uv(Callback(), (-1., -1., 0.))


def test_model_subclass_retains_evaluator_calls():
    class Observed(GeometryModel):
        calls = 0

        def _topology_face_point(self, face_id, u, v):
            self.calls += 1
            return super()._topology_face_point(face_id, u, v)

    model = Observed()
    face, _, _ = _patch(model)
    model.calls = 0
    model.face_support_local_uv(face, (-1., 1., 0.))
    assert model.calls == 30 * 5
