"""A spline and a cylinder face: ends, touches, high degrees and weld lines."""

import math

import numpy as np
import pytest

from anygeometry import IntersectionBatchPolicy, apply_intersections, plan_intersections, query_intersection
from anygeometry import _curve_quadric_contacts as contacts
from anygeometry import curved_intersections
from anygeometry.generators import cylinder

TOLERANCE = 1.0e-8
EXACT_ROUTE = "r4_certified_bezier_cylinder_trim"


def pipe(radius=1.0):
    """A quarter of a pipe along z, from x to y."""

    model = cylinder(radius, 4.0, origin=(0, 0, 0), axis=(0, 0, 1.0), radial_direction=(1.0, 0, 0),
                     circumferential_segments=4)
    face, = (item for item, value in model.faces.items()
             if np.all(np.concatenate([model.evaluate_edge_many(side.edge, [0.5]) for side in value.loop])[:, :2] > -1e-9))
    return model, face


def raised(points, degree):
    """The same curve with more control points."""

    points = [np.asarray(point, dtype=float) for point in points]
    while len(points) <= degree:
        size = len(points)
        points = [points[0], *((at / size) * points[at - 1] + (1.0 - at / size) * points[at] for at in range(1, size)),
                  points[-1]]
    return points


def ask(model, face, points, reverse=False):
    ids = model.add_points([tuple(map(float, point)) for point in (points[::-1] if reverse else points)])
    result = query_intersection(model, ("edge", model.add_spline(ids[0], ids[1:-1], ids[-1])), ("face", face))
    places = [item.first_parameter[0] for item in result.components if item.first_parameter is not None]
    return result, sorted(1.0 - at for at in places) if reverse else places


def on_pipe(angle, height, radius=1.0):
    return np.array((radius * math.cos(angle), radius * math.sin(angle), height))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("degree", [2, 3, 5, 8])
@pytest.mark.parametrize("angle", [0.3, 0.7, 1.1])
def test_a_spline_that_ends_on_a_pipe_touches_it_there(angle, degree, reverse):
    model, face = pipe()
    start = on_pipe(angle, 1.7)
    result, places = ask(model, face, raised((start, 1.4 * start, 2.0 * start + (0.1, 0.2, 0.3)), degree), reverse)
    assert result.kind.value == "touch_point" and places == [pytest.approx(0.0, abs=1e-15)]
    # Through the pipe it leaves by the other side, and the end is still there.
    inner = (start, 0.6 * start * (1, 1, 1.5), on_pipe(1.4 - angle, 2.2, 1.5))
    result, places = ask(model, face, raised(inner, degree), reverse)
    assert result.kind.value == "cross" and places == [pytest.approx(0.0, abs=1e-15), pytest.approx(0.65, abs=0.25)]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("degree", [2, 3, 6])
@pytest.mark.parametrize("depth, kind", [(-2.0, "disjoint"), (-0.5, "tangent"), (0.0, "tangent"), (0.5, "tangent"),
                                         (50.0, "cross")])
def test_a_touch_within_tolerance_is_one_contact(depth, kind, degree, reverse):
    # The curve bends away from the pipe; its lowest point is at u = 1/2, ``depth`` tolerances inside.
    model, face = pipe()
    foot = on_pipe(0.8, 2.0, 1.0 - depth * TOLERANCE)
    normal, along = foot * (1, 1, 0) / np.hypot(*foot[:2]), np.array((0.0, 0.0, 1.0))
    ends = [foot + side * 0.5 * along + 0.2 * normal for side in (-1.0, 1.0)]
    result, places = ask(model, face, raised((ends[0], 2.0 * foot - 0.5 * (ends[0] + ends[1]), ends[1]), degree), reverse)
    assert result.kind.value == kind
    if kind == "tangent":
        assert places == [pytest.approx(0.5, abs=1e-3)]
    else:
        assert len(places) == (2 if kind == "cross" else 0)


def test_an_ordinary_crossing_keeps_the_exact_answer(monkeypatch):
    model, face = pipe()
    points = [(0.1, 0.2, 1.0), (0.6, 0.9, 1.5), (0.9, 1.6, 2.5)]
    result, _places = ask(model, face, points)
    monkeypatch.setattr(curved_intersections, "_spline_cylinder_result", lambda *args: args[3])
    before, _places = ask(model, face, points)
    assert result.kind.value == "cross" and result.certificate == before.certificate
    assert result.certificate.algorithm == EXACT_ROUTE
    for one, other in zip(result.components, before.components, strict=True):
        assert (one.witnesses, one.first_parameter, one.second_parameter, one.max_residual, one.certificate) == (
            other.witnesses, other.first_parameter, other.second_parameter, other.max_residual, other.certificate)


@pytest.mark.parametrize("reverse", [False, True])
def test_a_passage_at_a_side_stays_a_touch_when_an_end_is_added(reverse):
    model, face = pipe()
    points = [(0.5, 0.0, 1.0), (1.0, 0.0, 1.5), (1.5, 0.0, 2.0)]        # out exactly at the side y = 0
    alone, places = ask(model, face, points, reverse)
    assert alone.kind.value == "touch_point" and alone.certificate.algorithm == EXACT_ROUTE and places == [0.5]
    # The same passage of a curve that starts on the pipe.
    start = on_pipe(0.9, 1.0)
    side = np.array((1.0, 0.0, 1.5))
    points = [start, 2.0 * side - 0.5 * (start + (1.5, -0.5, 2.0)), np.array((1.5, -0.5, 2.0))]
    both, places = ask(model, face, points, reverse)
    assert both.kind.value == "touch_point" and places[0] == pytest.approx(0.0, abs=1e-15)
    assert places[1] == pytest.approx(0.5, abs=1e-9)


@pytest.mark.parametrize("radial", [(1.0, 0.0, 0.0), (0.6, 0.8, 0.0), (0.0, 1.0, 0.0)])
@pytest.mark.parametrize("degree", [2, 3, 4, 8])
def test_a_passage_at_a_side_has_one_name_whatever_the_degree_or_frame(degree, radial):
    # The exact route answers only the first frame, up to degree three; it calls such a passage a touch.
    along, across = np.array(radial), np.array((-radial[1], radial[0], 0.0))
    model = cylinder(1.0, 4.0, origin=(0, 0, 0), axis=(0, 0, 1.0), radial_direction=radial, circumferential_segments=4)
    points = [x * along + (0.0, 0.0, z) for x, z in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0))]
    beside = [point + 0.01 * across for point in points]
    found = []
    for face in model.faces:
        result, places = ask(model, face, raised(points, degree))
        if places:
            assert result.kind.value == "touch_point" and places == [pytest.approx(0.5, abs=1e-12)]
            found.append(ask(model, face, raised(beside, degree))[0].kind.value)
        else:
            assert result.kind.value == "disjoint"
    assert sorted(found) == ["cross", "disjoint"]


@pytest.mark.parametrize("height", [0.0, 0.5, 0.9])
@pytest.mark.parametrize("off, kind", [(0.0, "touch_point"), (0.6, "touch_point"), (0.9, "touch_point"), (1.2, "tangent")])
def test_a_touch_at_a_side_is_named_by_its_foot_on_the_pipe(off, kind, height):
    # The curve crosses the ring z = 0 slantwise; its lowest point is ``off`` tolerances past it, ``height`` off the pipe.
    model, face = pipe()
    foot = on_pipe(0.8, off * TOLERANCE, 1.0 + height * TOLERANCE)
    normal, along = on_pipe(0.8, 0.0), np.array((-0.8 * math.sin(0.8), 0.8 * math.cos(0.8), 0.6))
    ends = [foot + side * 0.5 * along + 0.2 * normal for side in (-1.0, 1.0)]
    points = (ends[0], 2.0 * foot - 0.5 * (ends[0] + ends[1]), ends[1])
    for degree in (2, 5):
        result, places = ask(model, face, raised(points, degree))
        assert result.kind.value == kind and places == [pytest.approx(0.5, abs=1e-3)]


def test_a_spline_in_the_pipe_is_left_to_the_exact_route(monkeypatch):
    model, face = pipe(5.0)
    monkeypatch.setattr(curved_intersections, "quadric_contacts", lambda *args: pytest.fail("the curve is in the face"))
    result, _places = ask(model, face, [(3.0, 4.0, 1.0), (3.0, 4.0, 2.0), (3.0, 4.0, 3.0)])
    assert result.kind.value == "unclassified" and result.certificate.algorithm == EXACT_ROUTE
    assert "coincident cylinder intervals" in result.diagnostics[0]


@pytest.mark.parametrize("off, clear", [(0.0, False), (0.4, False), (-0.4, False), (2.0, True), (-2.0, True)])
def test_a_spline_that_follows_the_pipe_within_tolerance_is_not_called_clear(off, clear):
    model, face = pipe()
    for heights in ((1.0, 2.0, 3.0), (-1.0, 2.0, 5.0), (-1.0, 0.5, 2.0)):       # also past one end, and past both
        for degree in (2, 5):
            result, _places = ask(model, face, raised([on_pipe(0.8, height, 1.0 + off * TOLERANCE) for height in heights],
                                                      degree))
            assert result.kind.value == ("disjoint" if clear else "unclassified")
            assert clear or "runs along the cylinder" in result.diagnostics[1]


def test_one_proved_passage_of_a_spline_that_runs_along_the_pipe_keeps_the_exact_answer():
    model, face = pipe()
    points = [on_pipe(0.8, height, 1.0 + off * TOLERANCE) for height, off in ((-1.0, -0.5), (2.0, 0.0), (5.0, 0.5))]
    result, places = ask(model, face, points)
    assert result.kind.value == "cross" and result.certificate.algorithm == EXACT_ROUTE
    assert places == [pytest.approx(0.5, abs=1e-6)]


@pytest.mark.parametrize("reverse", [False, True])
def test_a_contact_where_the_spline_has_no_direction(reverse):
    model, face = pipe()
    start = on_pipe(0.7, 1.7)
    result, places = ask(model, face, (start, start, 1.5 * start), reverse)
    assert result.kind.value == "touch_point" and places == [0.0]
    cusp = [start + step for step in ((0.4, 0.3, 0.2), (-0.4 / 3, -0.1, -0.2 / 3), (-0.4 / 3, -0.1, 0.2 / 3), (0.4, 0.3, -0.2))]
    result, places = ask(model, face, cusp, reverse)
    assert len(places) == 1 and places == [pytest.approx(0.5, abs=1e-3)] and result.kind.value in ("tangent", "cross")


def test_a_contact_that_is_not_settled_is_refused(monkeypatch):
    model, face = pipe()

    def refuse(*args):
        raise contacts.CurveQuadricRefusal("because")

    monkeypatch.setattr(curved_intersections, "quadric_contacts", refuse)
    result, places = ask(model, face, [(0.1, 0.2, 1.0), (0.6, 0.9, 1.5), (0.9, 1.6, 2.5)])
    assert result.kind.value == "unclassified" and not places
    assert result.diagnostics == (contacts.CURVE_QUADRIC_CONTACT_REFUSED, "because")


def test_a_passage_where_no_contact_is_proved_is_refused_not_dropped(monkeypatch):
    model, face = pipe()
    points = [(0.1, 0.2, 1.0), (0.6, 0.9, 1.5), (0.9, 1.6, 2.5)]
    monkeypatch.setattr(curved_intersections, "quadric_contacts", lambda *args: contacts.QuadricContacts(()))
    result, places = ask(model, face, points)
    assert result.kind.value == "unclassified" and not places
    assert result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED and "no contact was proved" in result.diagnostics[1]
    assert ask(model, face, [(0.1, 0.2, 1.0), (0.2, 0.3, 1.5), (0.3, 0.2, 2.0)])[0].kind.value == "disjoint"


@pytest.fixture(scope="module")
def joint():
    """A pipe of radius 1 along x and a brace of radius 0.4 at 45 degrees, joined."""

    model = cylinder(1.0, 8.0, origin=(-4.0, 0, 0), axis=(1.0, 0, 0), radial_direction=(0, 1.0, 0),
                     circumferential_segments=4)
    model.insert_model(cylinder(0.4, 5.0, origin=(0, 0, 0), axis=(math.sqrt(0.5), 0, math.sqrt(0.5)),
                                radial_direction=(0, 1.0, 0), circumferential_segments=4))
    policy = IntersectionBatchPolicy()
    apply_intersections(model, plan_intersections(model, tuple(model.faces), policy=policy), policy=policy)
    found = []
    for identifier, face in model.faces.items():
        for side in face.loop:
            if type(model.edges[side.edge].curve) in contacts._intersection_curves() and face.surface.radius == 1.0:
                found.append((identifier, side.edge))
    assert found
    return model, found


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("degree", [2, 3, 5])
def test_splines_at_a_weld_line_are_answered(joint, degree, reverse):
    model, sides = joint
    for face, side in sides:
        foot = np.asarray(model.evaluate_edge_many(side, [0.4]))[0]
        normal = foot * (0, 1, 1) / np.hypot(*foot[1:])
        points = raised((foot, foot + 0.5 * normal, foot + 0.9 * normal + (0.3, 0.2, 0.0)), degree)
        result, places = ask(model, face, points, reverse)
        assert result.kind.value == "touch_point" and places == [pytest.approx(0.0, abs=1e-15)]
        above = [point + 0.01 * normal for point in points]
        assert ask(model, face, above, reverse)[0].kind.value == "disjoint"


def test_a_side_with_only_bounds_refuses_a_spline_and_is_not_sampled(joint, monkeypatch):
    def refuse(*args):
        raise contacts.CurveQuadricBoxRefusal("only bounds")

    monkeypatch.setattr(curved_intersections, "quadric_contacts", refuse)
    monkeypatch.setattr(curved_intersections, "_curve_surface_samples", lambda *args, **kwargs: pytest.fail("sampled"))
    model, ((face, side), *_rest) = joint
    foot = np.asarray(model.evaluate_edge_many(side, [0.4]))[0]
    result, places = ask(model, face, (0.5 * foot, foot, 1.5 * foot))
    assert result.kind.value == "unclassified" and not places
    assert result.diagnostics == (contacts.CURVE_QUADRIC_CONTACT_REFUSED, "only bounds")


def test_a_spline_fitted_to_a_weld_line_does_not_take_long(joint, monkeypatch):
    # Counted in chords looked at, not in seconds.
    model, ((face, side), *_rest) = joint
    spent, near = [], contacts._Sides.near

    def counted(self, *args):
        spent.append(self)
        return near(self, *args)

    monkeypatch.setattr(contacts._Sides, "near", counted)
    at = (1.0 - np.cos(np.pi * np.arange(9) / 8)) / 2.0
    basis = np.array([[math.comb(8, k) * u ** k * (1.0 - u) ** (8 - k) for k in range(9)] for u in at])
    controls = np.linalg.solve(basis, np.asarray(model.evaluate_edge_many(side, 0.05 + 0.9 * at)))
    result, _places = ask(model, face, controls)
    assert result.kind.value == "unclassified" and result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED
    assert len({id(item) for item in spent}) == 1 and spent[0].work < 1.01 * contacts.SPLINE_WORK


def test_the_sides_of_a_face_are_certified_for_a_contact_the_exact_route_cannot_give(joint, monkeypatch):
    from anygeometry.r4_query_trim import QueryTrim
    from anygeometry.r4_trim_membership import TrimMembershipRefusal

    def refuse(self, tolerance):
        raise TrimMembershipRefusal(self.face_id, "query_trim", "no")

    monkeypatch.setattr(QueryTrim, "certify", refuse)
    model, ((face, side), *_rest) = joint
    foot = np.asarray(model.evaluate_edge_many(side, [0.4]))[0]
    result, places = ask(model, face, (foot, 1.5 * foot, 2.0 * foot))
    assert result.kind.value == "unclassified" and not places and "query_trim: no" in result.diagnostics[0]


def test_a_spline_member_that_ends_on_a_pipe_has_that_contact():
    model, face = pipe()
    start = on_pipe(0.7, 1.7)
    ids = model.add_points([tuple(map(float, point)) for point in (start, 1.4 * start, 2.0 * start + (0.1, 0.2, 0.3))])
    member = model.add_member([model.add_spline(ids[0], ids[1:2], ids[2])])
    result = query_intersection(model, ("member", member), ("face", face))
    assert result.kind.value == "touch_point"
    assert [item.first_parameter[0] for item in result.components] == [pytest.approx(0.0, abs=1e-15)]
