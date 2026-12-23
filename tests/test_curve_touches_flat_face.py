"""A curve against a flat face: a touch and a shallow dip are found wherever they lie along the curve.

The query used to sample the curve and answer DISJOINT when no sample hit, so
a touch between two samples was certified as clearance.
"""

import math
import random
from dataclasses import replace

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


POSITIONS = [205 / 512, 0.5, *(random.Random(7).uniform(0.15, 0.85) for _ in range(3))]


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
