"""A curve against a flat face: a touch and a shallow dip are found wherever they lie along the curve.

The query used to sample the curve and answer DISJOINT when no sample hit, so
a touch between two samples was certified as clearance.
"""

import math
import random
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import GeometryModel, Plane
from anygeometry._curve_plane_contacts import plane_contacts
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.errors import GeometryError
from anygeometry.intersections import IntersectionKind, apply_imprint, plan_imprint, query_intersection

TOLERANCE = 1e-8        # the default surface residual
RADIUS = 0.25


def _turned(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array(((1, 0, 0), (0, c, -s), (0, s, c))) @ np.array(((c, -s, 0), (s, c, 0), (0, 0, 1)))


def _plate(support="plane", turn=0.0, hole=None):
    model = GeometryModel()
    rotation = _turned(turn)

    def place(x, y, z):
        return model.add_point(*(rotation @ (x, y, z)))

    def ring(points):
        items = [place(*point) for point in points]
        return [model.add_line(items[i], items[(i + 1) % len(items)]) for i in range(len(items))]

    surface = None
    if support == "plane":
        surface = Plane((0.0, 0.0, 0.0), tuple(rotation @ (1, 0, 0)), tuple(rotation @ (0, 1, 0)))
    face = model.add_face(ring(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0))), surface=surface)
    if hole is not None:
        loop = tuple(OrientedEdge(edge, True) for edge in ring(hole))
        model._put_entity("face", replace(model.faces[face], holes=(loop,)))
    return model, face, place


def _spline(model, place, turning, dip, x=0.5, y=0.5):
    """A parabola above the plate, lowest at parameter ``turning`` over (x, y): z = (t - turning)^2 - dip."""

    left = x - 0.5 * turning
    return model.add_spline(place(left, y, turning * turning - dip),
                            [place(left + 0.25, y, turning * turning - turning - dip)],
                            place(left + 0.5, y, (1 - turning) ** 2 - dip))


def _arc(model, place, turning, dip, x=0.5, y=0.5, radius=RADIUS):
    first, sweep = -math.pi / 2 - 1.4 * turning, 1.4

    def at(angle):
        return place(x + radius * math.cos(angle), y, radius - dip + radius * math.sin(angle))

    return model.add_arc(at(first), at(first + 0.5 * sweep), at(first + sweep))


def _query(model, edge, face):
    return query_intersection(model, ("edge", edge), ("face", face))


_RANDOM = random.Random(7)
POSITIONS = [205 / 512, 0.5, *(_RANDOM.uniform(0.15, 0.85) for _ in range(3))]


@pytest.mark.parametrize("turn", (0.0, 0.7))
@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("draw", (_spline, _arc))
def test_touch_is_one_tangent_contact(draw, support, turn):
    for turning in POSITIONS:
        model, face, place = _plate(support, turn)
        result = _query(model, draw(model, place, turning, 0.0), face)
        assert (result.kind, result.classified) == (IntersectionKind.TANGENT, True), turning
        (component,) = result.components
        assert component.first_parameter[0] == pytest.approx(turning, abs=1e-6)
        assert component.max_residual <= TOLERANCE
        assert component.witnesses[0] == pytest.approx(_turned(turn) @ (0.5, 0.5, 0.0), abs=1e-6)


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("dip", (1e-7, 1e-6, 1e-4, 1e-2))
def test_shallow_dip_is_two_crossings(dip, support):
    for turning in POSITIONS:
        model, face, place = _plate(support)
        result = _query(model, _spline(model, place, turning, dip), face)
        assert result.kind is IntersectionKind.CROSS
        found = [component.first_parameter[0] for component in result.components]
        assert found == pytest.approx([turning - math.sqrt(dip), turning + math.sqrt(dip)], abs=2e-5)
        assert all(component.max_residual <= TOLERANCE for component in result.components)
        model, face, place = _plate(support)
        result = _query(model, _arc(model, place, turning, dip), face)
        half = math.acos(1 - dip / RADIUS) / 1.4
        found = [component.first_parameter[0] for component in result.components]
        assert found == pytest.approx([turning - half, turning + half], abs=2e-5)


@pytest.mark.parametrize("draw", (_spline, _arc))
@pytest.mark.parametrize("gap", (1.1e-8, 1e-7, 1e-5, 1e-3))
def test_disjoint_separation_is_a_true_lower_bound(draw, gap):
    for turning in POSITIONS:
        model, face, place = _plate(turn=0.7)       # turned, so that the boxes overlap and the curve is examined
        result = _query(model, draw(model, place, turning, -gap), face)
        assert (result.kind, result.classified) == (IntersectionKind.DISJOINT, True)
        assert result.certificate.separation_bound == pytest.approx(gap - TOLERANCE, rel=1e-6, abs=1e-14)
        assert result.certificate.separation_bound <= gap


def test_elliptic_arc_touch():
    model, face, _place = _plate()
    curve = EllipticArc((0.5, 0.5, 0.1), (0.3, 0, 0), (0, 0, 0.1), math.pi + 0.3, 2.0)
    start, end = (model.add_point(*point) for point in curve.evaluate((0.0, 1.0)))
    result = _query(model, model.add_curve(start, end, curve), face)
    assert result.kind is IntersectionKind.TANGENT
    assert result.components[0].first_parameter[0] == pytest.approx((math.pi / 2 - 0.3) / 2, abs=1e-6)


@pytest.mark.parametrize("draw", (_spline, _arc))
@pytest.mark.parametrize("support", ("plane", "patch"))
def test_touch_belongs_to_the_closed_material(draw, support):
    for x, kind in ((0.0, "tangent"), (1.0, "tangent"), (-0.01, "disjoint"), (1.01, "disjoint")):
        model, face, place = _plate(support)
        result = _query(model, draw(model, place, 0.4137, 0.0, x=x), face)
        assert result.kind.value == kind, x
    # The curve is within tolerance of the plane for some 5e-5 either side of the
    # touch, so a plate edge 1e-5 away is still reached; one 1e-3 away is not.
    for beside, kind in ((1e-5, "tangent"), (1e-3, "disjoint")):
        for x in (-beside, 1.0 + beside):
            model, face, place = _plate(support)
            result = _query(model, draw(model, place, 0.4137, 0.0, x=x), face)
            assert result.kind.value == kind, x
            for component in result.components:
                assert -1e-7 <= component.witnesses[0][0] <= 1.0 + 1e-7
                assert component.max_residual <= TOLERANCE


@pytest.mark.parametrize("support", ("plane", "patch"))
def test_touch_over_a_hole_is_no_contact(support):
    hole = ((0.4, 0.4, 0), (0.6, 0.4, 0), (0.6, 0.6, 0), (0.4, 0.6, 0))
    for y, kind in ((0.5, "disjoint"), (0.8, "tangent")):
        model, face, place = _plate(support, hole=hole)
        assert _query(model, _spline(model, place, 0.4137, 0.0, y=y), face).kind.value == kind


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("radius", (0.025, 0.3, 2.5))
def test_arc_ending_tangentially_keeps_its_end_contact(support, radius):
    """A bilge or rounded corner: the contact is the arc's own end, at every plate edge as before."""

    for x, side, kind in ((0.5, 1, "touch_point"), (0.0, 1, "touch_point"), (0.0, -1, "touch_point")):
        model, face, place = _plate(support)
        at = [place(x + side * radius * math.sin(a), 0.5, radius - radius * math.cos(a))
              for a in (0.0, math.pi / 4, math.pi / 2)]
        result = _query(model, model.add_arc(*at), face)
        assert result.kind.value == kind
        assert [component.first_parameter[0] for component in result.components] == pytest.approx([0.0], abs=1e-9)


def test_every_contact_of_a_waving_spline_is_found():
    model, face, place = _plate()
    # z = (t - a)^2 (t - b)^2: two touches with a rise between them.
    a, b = 0.3137, 0.7219
    roots = np.polynomial.polynomial.polyfromroots((a, a, b, b))
    heights = [sum(math.comb(i, k) / math.comb(4, k) * roots[k] for k in range(i + 1)) for i in range(5)]
    points = [place(0.25 + i / 8, 0.5, value) for i, value in enumerate(heights)]
    result = _query(model, model.add_spline(points[0], points[1:-1], points[-1]), face)
    assert result.kind is IntersectionKind.TANGENT
    assert [item.first_parameter[0] for item in result.components] == pytest.approx([a, b], abs=1e-6)


def test_contact_that_cannot_be_told_from_the_tolerance_is_not_clearance():
    model, _face, place = _plate()
    edge = model.edges[_spline(model, place, 0.5, 0.0)]
    contacts, clearance = plane_contacts(model, edge, (0.0, 0.0, 1.0), (0.0, 0.0, -TOLERANCE), TOLERANCE)
    assert len(contacts) == 1 and clearance == 0.0
    contacts, clearance = plane_contacts(model, edge, (0.0, 0.0, 3.0), (0.0, 0.0, -2 * TOLERANCE), TOLERANCE)
    assert not contacts and clearance == pytest.approx(2 * TOLERANCE, rel=1e-12) and clearance <= 2 * TOLERANCE


@pytest.mark.parametrize("draw", (_spline, _arc))
def test_touching_member_is_connected_once_or_refused(draw):
    """A touch is never planned as nothing at all, nor as two joints a few nanometres apart."""

    for turning in POSITIONS:
        for dip in (0.0, 1e-9):
            model, face, place = _plate()
            member = model.add_member([draw(model, place, turning, dip)])
            result = query_intersection(model, model.handle("member", member), model.handle("face", face))
            assert result.classified and len(result.components) == 1
            vertices = len(model.vertices)
            try:
                plan = plan_imprint(model, result, policy="connect")
                apply_imprint(model, plan, policy="connect")
            except GeometryError:
                assert len(model.vertices) == vertices
            else:
                assert plan.operation.value == "member_sheet_relation"
                assert len(plan.batch_plan.contacts) == 1 and len(model.vertices) > vertices


def test_dipping_member_is_connected_at_both_crossings():
    for turning in POSITIONS:
        model, face, place = _plate()
        member = model.add_member([_spline(model, place, turning, 1e-6)])
        plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
        assert len(plan.batch_plan.contacts) == len(plan.result.components) == 2


def _bezier(model, place, *coordinates):
    """A spline from the power coefficients of its three coordinates."""

    degree = max(len(item) for item in coordinates) - 1
    controls = [[sum(math.comb(i, k) / math.comb(degree, k) * item[k] for k in range(min(i, len(item) - 1) + 1))
                 for item in coordinates] for i in range(degree + 1)]
    points = [place(*control) for control in controls]
    return model.add_spline(points[0], points[1:-1], points[-1])


def test_touch_that_wanders_over_the_plate_edge_is_found():
    """The curve is off the plate at the turning point and at both ends of the stretch near the plane."""

    model, face, place = _plate()
    u = np.polynomial.Polynomial((-0.5, 1))
    result = _query(model, _bezier(model, place, (-0.001 + 10 * u * (0.01 - u * u)).coef, [0.5], (1e-6 * u * u).coef),
                    face)
    assert result.kind is IntersectionKind.TANGENT
    assert -1e-8 <= result.components[0].witnesses[0][0] <= 1


def test_crossing_beside_a_sample_in_a_hole_is_found():
    model, face, place = _plate(hole=((0.2, 0.4, 0), (0.9995, 0.4, 0), (0.9995, 0.6, 0), (0.2, 0.6, 0)))
    edge = _spline(model, place, 102 / 256 + 0.0008, 0.000798 ** 2, x=0.9995 + 0.0004 - 5e-7)
    result = _query(model, edge, face)
    assert result.kind is IntersectionKind.CROSS
    assert result.components[0].witnesses[0][0] == pytest.approx(0.9995005, abs=2e-8)


def test_elliptic_arc_read_backwards_and_far_round_its_angle():
    curve = EllipticArc((0.5, 0.5, 0.1), (0.3, 0, 0), (0, 0, 0.1), math.pi + 0.3, 2.0)
    turn = _turned(0.7)
    low = 1e13 + math.ulp(1e13)     # the angle at which it reaches the plate
    far = EllipticArc(tuple(turn @ (0.5, 0.5, 0.1)), tuple(turn @ (-0.1 * math.sin(low), 0, -0.1 * math.cos(low))),
                      tuple(turn @ (0.1 * math.cos(low), 0, -0.1 * math.sin(low))), 1e13, 2.0)
    for drawn, tilt, kind in ((curve.subcurve(1.0, 0.0), 0.0, "tangent"),
                              (replace(curve, start_angle=curve.start_angle + 8 * math.pi), 0.0, "tangent"),
                              (far, 0.7, "unclassified")):      # its evaluated angle moves in steps of 0.002
        model, face, _place = _plate(turn=tilt)
        ends = [model.add_point(*point) for point in drawn.evaluate((0.0, 1.0))]
        assert _query(model, model.add_curve(*ends, drawn), face).kind.value == kind


def test_touch_at_the_very_edge_of_the_tolerance_ends():
    model, face, _place = _plate()
    curve = EllipticArc((0.5, 0.5, math.nextafter(0.1 + TOLERANCE, 1)), (0.3, 0, 0), (0, 0, 0.1), math.pi + 0.3, 2.0)
    ends = [model.add_point(*point) for point in curve.evaluate((0.0, 1.0))]
    assert _query(model, model.add_curve(*ends, curve), face).kind is IntersectionKind.UNCLASSIFIED


def test_flat_patch_with_large_uneven_sides_is_flat():
    first = np.array((214748365, 187904819, 402653184)) / 2 ** 18
    second = np.array((26844, 80531, 107375)) / 2 ** 18
    model = GeometryModel()
    points = [model.add_point(*point) for point in (0 * first, first / 2, first, first + second, second)]
    lines = [model.add_line(points[a], points[b]) for a, b in ((0, 1), (2, 1), (2, 3), (4, 3), (4, 0))]
    face = model.add_face(lines, corners=[0, 2, 3, 4])

    def place(x, y, z):
        return model.add_point(*(x * first + y * second + (0, 0, z)))

    assert _query(model, _spline(model, place, 205 / 512, 0.0), face).kind is IntersectionKind.TANGENT


def test_patch_that_is_not_flat_keeps_the_sampled_search():
    from anygeometry._curve_plane_contacts import flat_support

    for lift, flat in ((0.0, True), (1e-6, False), (0.1, False)):
        model = GeometryModel()
        points = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, lift), (0, 1, 0)))
        face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)])
        assert (flat_support(model, face, TOLERANCE) is not None) is flat


def test_crossing_that_cannot_be_projected_is_refused():
    model, _face, place = _plate()
    points = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                          surface=Plane((0, 0, 0), (1, 0, 0), (1, 1e-10, 0)))
    result = _query(model, _spline(model, place, 205 / 512, 2 ** -20, x=0.50000005), face)
    assert result.kind is IntersectionKind.UNCLASSIFIED
    assert "curve_plane_contact_refused" in result.diagnostics


def test_touch_is_measured_in_space():
    """9e-9 above and 9e-9 beside the plate is 1.27e-8 away, farther than the tolerance."""

    for beside, kind in ((9e-9, "disjoint"), (4e-9, "tangent")):
        for support in ("plane", "patch"):
            model, face, place = _plate(support)
            edge = model.add_spline(place(-beside, 0.2, 0.25 + 9e-9), [place(-beside, 0.5, -0.25 + 9e-9)],
                                    place(-beside, 0.8, 0.25 + 9e-9))
            assert _query(model, edge, face).kind.value == kind


def _plan(model, member, face):
    return plan_imprint(model, ("member", member), ("face", face), policy="connect")


def test_another_joint_does_not_stand_in_for_a_touch():
    model, face, place = _plate()
    a, b, c = (place(x, 0.5, 0.0625) for x in (0.1, 0.5, 0.9))
    member = model.add_member([model.add_spline(a, [place(0.3, 0.5, -0.0625 + 2e-9)], b), model.add_line(b, c)])
    assert not _plan(model, member, face).result.classified
    model, face, place = _plate()
    t = np.polynomial.Polynomial((0, 1))
    wave = (t - 0.25) ** 2 * (t - 0.75) ** 2 + 2e-9 - 4e-9 * t
    member = model.add_member([_bezier(model, place, [0.1, 0.8], [0.5], wave.coef)])
    assert not _plan(model, member, face).result.classified


def test_touch_of_a_patch_is_not_attached_as_a_crossing():
    model, face, place = _plate("patch")
    member = model.add_member([_spline(model, place, 205 / 512, -2e-9)])
    assert not _plan(model, member, face).result.classified


def test_touch_beside_an_interval_is_still_reported():
    model, face, place = _plate()
    a, b, c, d = (place(*item) for item in ((0.1, 0.5, 0.0625), (0.5, 0.5, 0.0625), (0.7, 0.5, 0), (0.9, 0.5, 0)))
    member = model.add_member([model.add_spline(a, [place(0.3, 0.5, -0.0625 + 2e-9)], b),
                               model.add_line(b, c), model.add_line(c, d)])
    result = query_intersection(model, ("member", member), ("face", face))
    assert result.kind is IntersectionKind.OVERLAP_CURVE and "curve_touches_flat_face" in result.diagnostics
    assert not _plan(model, member, face).result.classified


def test_undecided_contact_is_not_hidden_by_another_edge(monkeypatch):
    import anygeometry.curved_intersections as engine
    from anygeometry._curve_plane_contacts import CurveTouchRefusal

    def refuse(*_args):
        raise CurveTouchRefusal("not settled")

    monkeypatch.setattr(engine, "settle", refuse)
    model, face, place = _plate()
    a, b, c = (place(*item) for item in ((0.1, 0.5, 0.0625), (0.5, 0.5, 0.0625), (0.8, 0.5, -0.1)))
    member = model.add_member([model.add_spline(a, [place(0.3, 0.5, -0.0625)], b), model.add_line(b, c)])
    result = query_intersection(model, ("member", member), ("face", face))
    assert result.kind is IntersectionKind.UNCLASSIFIED and "curve_plane_contact_refused" in result.diagnostics


def _plate_with_bottom(draw_bottom, support="plane"):
    """The unit plate with its side along y = 0 drawn by ``draw_bottom(model, start, end)``."""

    model = GeometryModel()
    points = model.add_points(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)))
    lines = [draw_bottom(model, points[0], points[1]),
             *(model.add_line(points[i], points[(i + 1) % 4]) for i in (1, 2, 3))]
    face = model.add_face(lines, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)) if support == "plane" else None)
    return model, face, lambda x, y, z: model.add_point(x, y, z)


def _bowed(*control):
    return lambda model, start, end: model.add_spline(start, [model.add_point(*control)], end)


def test_patch_with_a_bent_side_keeps_the_sampled_answer():
    """A side 6e-10 out of the plane: the dip is 1.074e-8 below the patch itself, so it crosses twice."""

    model, face, place = _plate_with_bottom(_bowed(0.5, 0, 6e-10), "patch")
    result = _query(model, _spline(model, place, 0.5, 1.05e-8, y=0.2), face)
    assert result.kind is IntersectionKind.CROSS and len(result.components) == 2


def test_two_touches_parted_by_a_hole():
    h = 1 / 256
    c = 0.5 + 0.75 * h / 2
    model, face, place = _plate(hole=((c - 5e-4, 0.4, 0), (c - 5e-4, 0.6, 0), (c + 5e-4, 0.6, 0), (c + 5e-4, 0.4, 0)))
    t = np.polynomial.Polynomial([0, 1])
    edge = _bezier(model, place, [0.125, 0.75], [0.5], (192 * (t - 0.5) ** 2 * (t - 0.5 - h) ** 2).coef)
    result = _query(model, edge, face)
    assert result.kind is IntersectionKind.TANGENT
    assert [item.first_parameter[0] for item in result.components] == pytest.approx([0.5, 0.5 + h], abs=1e-9)


def test_patch_whose_line_carriers_do_not_meet_keeps_the_sampled_answer():
    from anygeometry.line_ranges import LineRange

    corners = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), dtype=float)
    model = GeometryModel()
    points = model.add_points(corners)
    edges = []
    for i in range(4):
        moved = corners + (0, 2 ** -27 if i % 2 == 0 else -2 ** -27, 0)
        edges.append(model.add_curve(points[i], points[(i + 1) % 4],
                                     LineRange(tuple(moved[i]), tuple(moved[(i + 1) % 4]))))
    face = model.add_face(edges)
    result = _query(model, _bezier(model, model.add_point, [0.125, 0.75], [-2 ** -28], [0.25, -1, 1]), face)
    assert result.kind is IntersectionKind.TANGENT and result.components[0].first_parameter == (0.5,)


@pytest.mark.parametrize("bow, off, lift, wrong", ((1048577, 524278, 3e-9, "tangent"), (1048579, 524279, 0, "disjoint")))
def test_curved_side_far_from_the_origin_is_not_read_finer_than_its_numbers(bow, off, lift, wrong):
    north, step = 6e6, math.ulp(6e6)
    model = GeometryModel()
    a, b, c, d = model.add_points(((0, north, 0), (1, north, 0), (1, north + 1, 0), (0, north + 1, 0)))
    bottom = model.add_spline(a, [model.add_point(0.5, north + bow * step, 0)], b)
    face = model.add_face([bottom, model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)],
                          surface=Plane((0, north, 0), (1, 0, 0), (0, 1, 0)))
    edge = _bezier(model, model.add_point, [0.4375, 0.125], [north + off * step], [0.25 + lift, -1, 1])
    assert _query(model, edge, face).kind.value != wrong


def test_crossing_beyond_a_plate_with_a_side_of_another_kind():
    from anygeometry.nurbs import NurbsCurve

    model, face, place = _plate("patch")
    corners = [model.add_point(*point) for point in ((0.1, 0.1, 0), (0.1, 0.3, 0), (0.3, 0.3, 0), (0.3, 0.1, 0))]
    side = NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((0.1, 0.1, 0), (0.1, 0.2, 0), (0.1, 0.3, 0)))
    lines = [model.add_curve(corners[0], corners[1], side),
             *(model.add_line(corners[i], corners[(i + 1) % 4]) for i in (1, 2, 3))]
    model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(line, True) for line in lines),)))
    result = _query(model, _bezier(model, place, [0.25, 1.25], [0.6], [0.16, -1, 1]), face)
    assert result.kind is IntersectionKind.CROSS and len(result.components) == 1


@pytest.mark.parametrize("off, kinds", ((1e-7, ("disjoint",)), (2e-8, ("unclassified",))))
def test_curve_running_along_a_curved_side_is_clear(off, kinds):
    model, face, place = _plate_with_bottom(_bowed(0.5, -0.2, 0))
    u = np.polynomial.Polynomial([-0.5, 1])
    x = 0.5 + 0.75 * u
    edge = _bezier(model, place, x.coef, (-0.4 * x * (1 - x) - off).coef, (1e-6 * u * u).coef)
    assert _query(model, edge, face).kind.value in kinds


def test_shallow_arc_well_clear_of_the_plate_is_clear():
    model, face, place = _plate(turn=0.7)
    edge = model.add_arc(place(-5.5, 0.5, 0.00106), place(0.5, 0.5, 0.001), place(6.5, 0.5, 0.00106))
    result = _query(model, edge, face)
    assert result.kind is IntersectionKind.DISJOINT
    assert result.certificate.separation_bound == pytest.approx(0.001, rel=1e-3)


@pytest.mark.parametrize("beside, kind", ((1.14e-8, "disjoint"), (0.9e-8, "tangent"), (-1e-7, "tangent")))
def test_touch_beside_a_curved_side(beside, kind):
    model, face, place = _plate_with_bottom(_bowed(0.5, 0.0005, 0))
    u, x = np.polynomial.Polynomial((-0.413, 1)), 128.5 / 256
    edge = _bezier(model, place, (x + 0.1 * u).coef, [0.001 * x * (1 - x) - beside], (u * u).coef)
    assert _query(model, edge, face).kind.value == kind


def test_curved_side_does_not_blur_the_straight_ones():
    for y in (0.998, 0.999999):
        model, face, place = _plate_with_bottom(_bowed(0.5, 0.2, 0))
        assert _query(model, _spline(model, place, 0.5, 0.0, y=y), face).kind is IntersectionKind.TANGENT


def test_side_without_a_bound_leaves_the_trim_rule_to_main():
    from anygeometry.nurbs import NurbsCurve

    flat = NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((0, 0, 0), (0.5, 0, 0), (1, 0, 0)))
    model, face, place = _plate_with_bottom(lambda model, start, end: model.add_curve(start, end, flat))
    assert _query(model, _spline(model, place, 0.413, 0.0, y=0.998), face).kind is IntersectionKind.TANGENT


def test_side_on_a_line_carrier_is_read_from_the_carrier():
    from anygeometry.line_ranges import LineRange

    corners = np.array(((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), dtype=float)
    model = GeometryModel()
    points = model.add_points(corners)
    moved = corners + (0, 8e-9, 0)
    lines = [model.add_curve(points[i], points[(i + 1) % 4], LineRange(tuple(moved[i]), tuple(moved[(i + 1) % 4])))
             for i in range(4)]
    face = model.add_face(lines, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    for y, kind in ((-6e-9, "disjoint"), (0.0, "tangent")):
        assert _query(model, _spline(model, model.add_point, 0.413, 0.0, y=y), face).kind.value == kind


def test_near_miss_that_climbs_away_beside_the_plate():
    model, face, place = _plate()
    u = np.polynomial.Polynomial((-0.413, 1))
    edge = _bezier(model, place, [-8e-9], (u - 9e-5).coef, (u * u).coef)
    assert _query(model, edge, face).kind is IntersectionKind.DISJOINT


def test_touch_found_once_by_the_samples_keeps_its_values():
    model, face, place = _plate()
    result = _query(model, _bezier(model, place, [0.125, 0.75], [0.5], [0.25, -1, 1]), face)
    assert result.kind is IntersectionKind.TANGENT
    assert result.components[0].first_parameter == (0.5,) and result.certificate.max_residual == 0.0


@pytest.mark.parametrize("gap", (9.4e-9, 9.999e-9, 10.001e-9, 10.6e-9))
def test_shallow_arc_side_is_read_on_its_exact_circle(gap):
    """The side's circle has a radius of 4464 km, and the kernel's evaluated points are 0.6 nm off it.

    The curve turns over the arc's middle point. Both bulge the same way, the arc far less, so there it is nearest;
    outside the plate, whose lowest point that is.
    """

    sag = 16.128e-6
    model = GeometryModel()
    points = model.add_points(((0, 0, 0), (24, 0, 0), (24, 4, 0), (0, 4, 0)))
    lines = [model.add_arc(points[0], model.add_point(12, -sag, 0), points[1]),
             *(model.add_line(points[i], points[(i + 1) % 4]) for i in (1, 2, 3))]
    face = model.add_face(lines, surface=Plane((0, 0, 0), (1, 0, 0), (0, 1, 0)))
    edge = _bezier(model, model.add_point, [11.75, 0.5], [-sag - gap], [0.25, -1, 1])
    controls = [[Fraction(float(value)) for value in point] for point in model._spline_points(model.edges[edge])]
    assert len({point[1] for point in controls}) == 1           # it runs level, at one distance below the arc's middle
    away = Fraction(-sag) - controls[0][1]
    middle = sum(point[0] for point in controls[:1] + 2 * controls[1:2] + controls[2:]) / 4
    height = sum(point[2] for point in controls[:1] + 2 * controls[1:2] + controls[2:]) / 4
    assert (middle, height) == (12, 0)
    result = _query(model, edge, face)
    assert result.classified and bool(result.components) == (away <= Fraction(1e-8))


@pytest.mark.parametrize("a, off, wrong", ((61 / 128, 39.8e-6, "tangent"), (44 / 128, 35.8e-6, "disjoint")))
def test_height_far_from_the_origin_comes_from_the_stored_numbers(a, off, wrong):
    north = 6e6
    model = GeometryModel()
    points = model.add_points(((0, north, 0), (1, north, 0), (1, north, 1), (0, north, 1)))
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                          surface=Plane((0, north, 0), (1, 0, 0), (0, 0, 1)))
    controls = [model.add_point(i / 8 - a - off, north + 7 * a * a - (14 * a * i - i * (i - 1)) / 8, 0.5)
                for i in range(9)]
    assert _query(model, model.add_spline(controls[0], controls[1:-1], controls[-1]), face).kind.value != wrong


def test_touch_far_from_the_origin_is_still_a_touch():
    north = 6e6
    model = GeometryModel()
    points = model.add_points(((0, north, 0), (1, north, 0), (1, north + 1, 0), (0, north + 1, 0)))
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                          surface=Plane((0, north, 0), (1, 0, 0), (0, 1, 0)))
    edge = _bezier(model, model.add_point, [0.25, 0.5], [north + 0.5], [0.413 ** 2, -0.826, 1])
    assert _query(model, edge, face).kind is IntersectionKind.TANGENT


H = 1 / 256
_T = np.polynomial.Polynomial([0, 1])


@pytest.mark.parametrize("x, z, at", (
    # A touch on the plate, then a crossing beside it, in one stretch within tolerance.
    (0.5 + 7 * H / 16 - _T, 12 * (_T - 0.5 - 3 * H / 8) ** 2 * (_T - 0.5 - 5 * H / 8), 0.5 + 3 * H / 8),
    # The curve starts beside the plate within tolerance of its plane, and touches it farther along.
    (_T - 5 * H / 16, 3 * (_T - 3 * H / 8) ** 2 * (_T + H / 8), 3 * H / 8)))
def test_touch_is_not_lost_to_another_contact_of_its_stretch(x, z, at):
    model, face, place = _plate()
    result = _query(model, _bezier(model, place, x.coef, [0.5], z.coef), face)
    assert result.kind is IntersectionKind.TANGENT
    assert [item.first_parameter[0] for item in result.components] == pytest.approx([at], abs=1e-6)


def _both_ways(z):
    """First parameters of the contacts of z(t) over x = 0.125 + 0.75 t, drawn forwards and backwards."""

    found = []
    for poly, back in ((z, False), (z(1 - _T), True)):
        model, face, place = _plate()
        result = _query(model, _bezier(model, place, [0.875, -0.75] if back else [0.125, 0.75], [0.5], poly.coef), face)
        at = [item.first_parameter[0] for item in result.components]
        found.append((result.kind, sorted(1 - t for t in at) if back else at))
    return found


def test_contacts_do_not_depend_on_the_direction_of_the_curve():
    u = _T - 0.5
    forward, backward = _both_ways(3 * u ** 4 + 4 * H * u ** 3 - 12 * H ** 2 * u ** 2 + 16 * H ** 4)
    assert forward[0] is backward[0] is IntersectionKind.TANGENT
    assert forward[1] == pytest.approx([0.5 - 2 * H, 0.5 + H], abs=1e-6)
    assert backward[1] == pytest.approx(forward[1], abs=1e-6)


def test_every_passage_of_a_flat_stretch_is_found():
    u, d = _T - 0.5, 1 / 1024
    z = 60 * u ** 5 - 150 * d * u ** 4 - 100 * d ** 2 * u ** 3 + 300 * d ** 3 * u ** 2 - 30 * d ** 5
    roots = sorted(0.5 + root.real for root in z(_T + 0.5).roots() if abs(root.imag) < 1e-9)
    assert len(roots) == 5
    for kind, at in _both_ways(z):
        assert kind is IntersectionKind.CROSS and at == pytest.approx(roots, abs=2e-5)


def test_curve_well_beside_a_straight_side_is_clear():
    model = GeometryModel()
    place = lambda x, y, z: model.add_point(x - y, x + y, z)  # noqa: E731
    points = [place(*item, 0) for item in ((0, 0), (20, 0), (20, 4), (0, 4))]
    face = model.add_face([model.add_line(points[i], points[(i + 1) % 4]) for i in range(4)],
                          surface=Plane((0, 0, 0), (1, 1, 0), (-1, 1, 0)))
    edge = model.add_spline(place(1, -2e-7, 2.5e-7), [place(2, -2e-7, -2.5e-7)], place(17, -2e-7, 2.5e-7))
    assert _query(model, edge, face).kind is IntersectionKind.DISJOINT


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("turn", (0.0, 0.7, 1.1))
@pytest.mark.parametrize("y", (0.0, 1.0))
def test_crossings_on_the_plate_edge_are_both_found(monkeypatch, support, turn, y):
    """Rounding puts each of them on either side of the edge; one the samples have keeps its values."""

    import anygeometry.curved_intersections as engine

    model, face, place = _plate(support, turn)
    edge = _arc(model, place, 0.5, 1e-3, y=y)
    result = _query(model, edge, face)
    assert [item.first_parameter[0] for item in result.components] == pytest.approx([0.436091, 0.563909], abs=1e-6)
    monkeypatch.setattr(engine, "settle", lambda *_args: None)
    assert set(_query(model, edge, face).components) <= set(result.components)


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("digits", (3, 4, 6, 9))
def test_bilge_arc_with_rounded_coordinates_keeps_its_answer(monkeypatch, support, digits):
    """Rounding lets the arc dip a little, beside the plate or through it, just past its end. That is one contact."""

    import anygeometry.curved_intersections as engine

    settle = engine.settle
    for radius, sweep in ((2.5, math.pi / 2), (0.3, math.pi / 2), (0.6, math.pi / 2), (0.025, math.pi / 2), (2.5, 0.5)):
        for edge_x, out in ((1.0, 1), (0.0, -1), (1.0, -1), (0.5, 1)):
            for back in (False, True):
                model, face, place = _plate(support)
                points = [place(round(edge_x + out * radius * math.sin(a), digits), 0.5,
                                round(radius - radius * math.cos(a), digits)) for a in (0, sweep / 2, sweep)]
                edge = model.add_arc(*(points[::-1] if back else points))
                result = _query(model, edge, face)
                monkeypatch.setattr(engine, "settle", lambda *_args: None)
                main = _query(model, edge, face)
                monkeypatch.setattr(engine, "settle", settle)
                if main.kind is IntersectionKind.DISJOINT:
                    # An end on a side that the trim leaves out for rounding is a contact all the same.
                    assert edge_x != 0.5 and result.classified
                    assert [item.first_parameter[0] for item in result.components] == pytest.approx([float(back)], abs=0.02)
                    continue
                assert (result.kind, result.components, result.diagnostics) == (
                    main.kind, main.components, main.diagnostics)


@pytest.mark.parametrize("side", ("line", "nurbs"))
@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("lift", (0.0, 0.05))
def test_touch_just_before_a_curve_runs_out_over_the_edge(side, back, lift):
    """The near end is 1.5e-5 beyond the plate, within tolerance of its plane; the far end is on the plate or above it."""

    from anygeometry.nurbs import NurbsCurve

    straight = NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((0, 0, 0), (0.5, 0, 0), (1, 0, 0)))
    model, face, place = _plate_with_bottom(
        (lambda model, a, b: model.add_line(a, b)) if side == "line" else
        (lambda model, a, b: model.add_curve(a, b, straight)))
    touch = 1 - 5e-5
    z, x = (_T + lift) * (_T - touch) ** 2, 0.400015 + 0.6 * _T
    if back:
        z, x = z(1 - _T), x(1 - _T)
    result = _query(model, _bezier(model, place, x.coef, [0.5], z.coef), face)
    at = [1 - item.first_parameter[0] if back else item.first_parameter[0] for item in result.components]
    if lift or back:
        assert result.kind is IntersectionKind.TANGENT
    # Forwards, main takes the start for a crossing as well.
    assert at and max(at) == pytest.approx(touch, abs=2e-5)


_A = 0.5 + 1 / 512


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("x, z, expected", (
    # From the plate, and through it with a wiggle of 6e-9.
    (0.2 + 0.6 * _T, _T * ((_T - _A) ** 3 - 1e-5 * (_T - _A)), (0, _A - 1e-5 ** 0.5, _A, _A + 1e-5 ** 0.5)),
    # In the plane but 0.5 mm beside the plate, through it at 0.001, and ending on it.
    (0.8 * _T - 0.0005, _T * (_T - 0.001) * (1 - _T), (0.001, 1)),
    # From the plate, and 0.5 micrometres through it between two samples 0.3 m away.
    (0.2 + 0.6 * _T, -_T * ((_T - _A) ** 2 - 1e-6), (0, _A - 1e-3, _A + 1e-3))))
def test_crossing_away_from_the_end_is_not_left_out(x, z, expected, back):
    model, face, place = _plate()
    if back:
        x, z = x(1 - _T), z(1 - _T)
    result = _query(model, _bezier(model, place, x.coef, [0.5], z.coef), face)
    at = sorted(1 - item.first_parameter[0] if back else item.first_parameter[0] for item in result.components)
    assert at == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("gap, touching", ((1e-4, True), (2e-5, True), (2e-4, False)))
def test_arc_that_starts_beside_the_plate_and_grazes_over_its_edge(gap, touching, back, support):
    """gap^2 / 2R above the plate where it passes the edge: 5e-9, 2e-10 and 2e-8."""

    model, face, place = _plate(support)
    points = [place(-gap + math.sin(a), 0.5, 1 - math.cos(a))
              for a in (0, math.pi / 4, math.pi / 2)]
    result = _query(model, model.add_arc(*(points[::-1] if back else points)), face)
    if not touching:
        assert result.classified and result.kind is IntersectionKind.DISJOINT
        return
    # A sample can hit the shortest gap; main calls that contact a crossing.
    assert result.kind in (IntersectionKind.TANGENT, IntersectionKind.CROSS)
    assert len(result.components) == 1
    assert result.components[0].witnesses[0] == pytest.approx((0, 0.5, 0), abs=2e-4)


def test_elliptic_arc_touches_a_plate_without_a_stored_plane():
    model, face, _place = _plate("patch")
    curve = EllipticArc((0.5, 0.5, 0.1), (0.3, 0, 0), (0, 0, 0.1), math.pi + 0.3, 2.0)
    ends = [model.add_point(*point) for point in curve.evaluate((0.0, 1.0))]
    assert _query(model, model.add_curve(*ends, curve), face).kind is IntersectionKind.TANGENT


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("gap, touching", ((2e-7, True), (1e-6, True), (2e-4, False)))
def test_arc_that_starts_beside_a_bowed_side_and_grazes_over_it(gap, touching, support):
    """The bottom side bows out to y = -0.1; the arc comes in over it anywhere along one of the side's chords."""

    model, face, _place = _plate_with_bottom(
        lambda model, a, b: model.add_arc(a, model.add_point(0.5, -0.1, 0), b), support)
    radius = 1.3
    centre = np.array((0.5, radius - 0.1, 0.0))
    for step in range(12):
        a = 0.1 + step / 12 * 2 * math.asin(0.5 / radius) / 256
        out, up = np.array((math.sin(a), -math.cos(a), 0.0)), np.array((0.0, 0.0, 1.0))
        points = [centre + (radius + gap - math.sin(b)) * out + (1 - math.cos(b)) * up
                  for b in (0, math.pi / 4, math.pi / 2)]
        result = _query(model, model.add_arc(*(model.add_point(*point) for point in points)), face)
        assert result.classified and len(result.components) == touching
        assert (result.kind is IntersectionKind.DISJOINT) != touching


@pytest.mark.parametrize("support", ("plane", "patch"))
def test_arc_that_starts_just_inside_a_round_hole_and_grazes_over_its_edge(support):
    """It starts 1e-6 off the material, at a joint of the hole's four arcs, and heads onto the plate."""

    model, face, place = _plate(support)

    def on(a, r=0.2):
        return place(0.5 + r * math.cos(a), 0.5 + r * math.sin(a), 0)

    joints = [on(i * math.pi / 2) for i in range(4)]
    ring = [model.add_arc(joints[i], on((i + 0.5) * math.pi / 2), joints[(i + 1) % 4]) for i in range(4)]
    model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(edge, True) for edge in ring),)))
    points = [place(0.5, 0.7 - 1e-6 + math.sin(b), 1 - math.cos(b)) for b in (0, math.pi / 4, math.pi / 2)]
    result = _query(model, model.add_arc(*points), face)
    assert result.classified and len(result.components) == 1
    assert result.components[0].witnesses[0] == pytest.approx((0.5, 0.7, 0), abs=2e-4)


def _leaving_arc(radius, chord, length, x=0.3, z=0.0):
    """An arc that starts at height ``z``, dips through the plane beyond it and is back at ``z`` after ``chord``."""

    first, up = -math.pi / 2 - math.asin(chord / 2 / radius), math.sqrt(radius ** 2 - chord ** 2 / 4)
    at = [first + share * length / radius for share in (0, 0.5, 1)]
    return [(x + chord / 2 + radius * math.cos(angle), 0.5, z + up + radius * math.sin(angle)) for angle in at]


def _contacts(points, back, support="plane", turn=0.0, hole=None, spline=False):
    model, face, place = _plate(support, turn, hole)
    at = [place(*point) for point in (points[::-1] if back else points)]
    edge = model.add_spline(at[0], at[1:-1], at[-1]) if spline else model.add_arc(*at)
    result = _query(model, edge, face)
    assert result.classified
    return sorted(1 - item.first_parameter[0] if back else item.first_parameter[0] for item in result.components)


@pytest.mark.parametrize("turn", (0.0, 0.7))
@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("back", (False, True))
def test_curve_that_comes_back_through_the_plate_near_its_end_has_both_contacts(back, support, turn):
    """The second contact is within 1/256 of the curve from the end, but the curve leaves the plate in between."""

    for radius, chord, length in ((10, 0.2, 60), (10, 0.03, 20), (100, 0.2, 200), (2.5, 0.05, 15)):
        found = _contacts(_leaving_arc(radius, chord, length), back, support, turn)
        assert found == pytest.approx([0, 2 * radius * math.asin(chord / 2 / radius) / length], abs=1e-7)
    # 100 m of spline: z = 100 t (t - 0.003).
    found = _contacts([(0.3, 0.5, 0), (50.3, 0.5, -0.15), (100.3, 0.5, 99.7)], back, support, turn, spline=True)
    assert found == pytest.approx([0, 0.003], abs=1e-7)


@pytest.mark.parametrize("support", ("plane", "patch"))
def test_dip_of_rounding_size_stays_one_contact_with_its_end(support):
    """Up to 0.01 mm (1000 tolerances) off the plate, as rounded coordinates cause it; beyond that, two."""

    for depth, count in ((1e-7, 1), (0.9e-5, 1), (1.1e-5, 2), (1e-4, 2)):
        chord = 2 * math.sqrt(2 * 10 * depth)
        assert len(_contacts(_leaving_arc(10, chord, 60), False, support)) == count, depth


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("support", ("plane", "patch"))
def test_curve_that_comes_back_on_the_other_side_of_a_hole_has_both_contacts(support, back):
    """It stays within 1e-6 of the plane, but 2 mm from the plate."""

    hole = ((0.302, 0.4, 0), (0.302, 0.6, 0), (0.306, 0.6, 0), (0.306, 0.4, 0))
    found = _contacts(_leaving_arc(10, 0.008, 6), back, support, hole=hole)
    assert found == pytest.approx([0, 0.008 / 6], abs=1e-6)


@pytest.mark.parametrize("back", (False, True))
def test_curve_that_comes_back_later_keeps_its_answer(monkeypatch, back):
    """Beyond 1/256 of the curve its samples decide, as before, also where they find one flat passage twice."""

    from anygeometry import _curve_plane_contacts, _curve_quadric_contacts

    t = np.polynomial.Polynomial((0, 1))
    curves = [([0.2, 0.6], (1e-6 * t * (t - 0.6) * (1 + 0.3 * t) * k).coef) for k in (1, 100, 1e4)]
    curves += [([0.2, 0.6], (k * t * (t - at)).coef) for k in (1e-5, 1, 100) for at in (0.0040, 0.0100, 0.3)]
    curves.append(([0.2, 0.6], (0.0025 * t * (t - 0.6) * ((t - 0.6) ** 2 + 1e-4)).coef))
    for x, z in curves:
        found = []
        for never in (False, True):
            model, face, place = _plate()
            x_, z_ = (np.polynomial.Polynomial(item) for item in (x, z))
            if back:
                x_, z_ = x_(1 - t), z_(1 - t)
            if never:
                monkeypatch.setattr(_curve_plane_contacts, "_leaves_beside", lambda *_: False)
                monkeypatch.setattr(_curve_quadric_contacts, "LEAVE", 1e30)
            result = _query(model, _bezier(model, place, x_.coef, [0.5], z_.coef), face)
            monkeypatch.undo()
            found.append((result.kind, [item.first_parameter for item in result.components], result.diagnostics))
        assert found[0] == found[1]


def test_return_past_very_many_sides_is_reported(monkeypatch):
    from anygeometry import _curve_quadric_contacts

    monkeypatch.setattr(_curve_quadric_contacts._Sides, "MOST_WORK", 0)
    hole = ((0.302, 0.4, 0), (0.302, 0.6, 0), (0.306, 0.6, 0), (0.306, 0.4, 0))
    assert len(_contacts(_leaving_arc(10, 0.008, 6), False, hole=hole)) == 2


@pytest.mark.parametrize("support", ("plane", "patch"))
@pytest.mark.parametrize("back", (False, True))
def test_member_that_comes_back_through_the_plate_is_connected_twice(back, support):
    model, face, place = _plate(support)
    points = _leaving_arc(10, 0.2, 60)
    member = model.add_member([model.add_arc(*(place(*point) for point in (points[::-1] if back else points)))])
    plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
    assert len(plan.result.components) == 2
    apply_imprint(model, plan, policy="connect")
    assert len(model.attachments) == 2
