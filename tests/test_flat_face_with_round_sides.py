"""A flat face ends at its round sides, not at the chords of the sampled trim polygon (owner decision 290).

The polygon has 16 chords a side, so it lies up to 0.5 % of the radius (for a half circle a side) inside a round hole's
rim or a round plate's.
The expected answers come from the distance to the circle or ellipse itself.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from anygeometry import GeometryModel, Plane
from anygeometry.curves import DegenerateArcError
from anygeometry.entities import OrientedEdge
from anygeometry.errors import GeometryError
from anygeometry.exact_curves import EllipticArc
from anygeometry.intersections import apply_imprint, plan_imprint, query_intersection
from anygeometry.line_ranges import LineRange

KINDS = ("line end", "line through", "arc end", "arc through", "bilge end", "spline end", "spline through")


def _ring(model, radius, sides, flat=1.0):
    corners = [(radius * math.cos(math.pi * k / sides), flat * radius * math.sin(math.pi * k / sides), 0)
               for k in range(2 * sides)]
    points = [model.add_point(*corner) for corner in corners]
    if flat == 1.0:
        return [model.add_arc(points[k], points[k + 1], points[(k + 2) % (2 * sides)]) for k in range(0, 2 * sides, 2)]
    return [model.add_curve(points[k], points[(k + 2) % (2 * sides)], EllipticArc(
        (0, 0, 0), (radius, 0, 0), (0, flat * radius, 0), math.pi * k / sides, 2 * math.pi / sides))
        for k in range(0, 2 * sides, 2)]


def _plate(shape, radius, sides, support="plane", flat=1.0):
    model, wide = GeometryModel(), 4 * radius
    surface = Plane((-wide, -wide, 0), (2 * wide, 0, 0), (0, 2 * wide, 0)) if support == "plane" else None
    if shape == "round plate":
        return model, model.add_face(_ring(model, radius, sides, flat), surface=surface)
    points = [model.add_point(x * wide, y * wide, 0) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    face = model.add_face([model.add_line(one, other) for one, other in zip(points, points[1:] + points[:1])],
                          surface=surface)
    hole = tuple(OrientedEdge(edge, True) for edge in _ring(model, radius, sides, flat))
    model._put_entity("face", replace(model.faces[face], holes=(hole,)))
    return model, face


def _edge(model, kind, at, heading, size, back=False):
    def place(along, up):
        return model.add_point(at[0] + size * along * math.cos(heading), at[1] + size * along * math.sin(heading),
                               size * up)

    points = {
        "line end": ((0, 0), (0.2, 1)), "line through": ((-0.2, -1), (0.2, 1)),
        "arc end": ((0, 0), (1 - math.cos(0.5), math.sin(0.5)), (1 - math.cos(1), math.sin(1))),
        "arc through": ((1 - math.cos(0.5), -math.sin(0.5)), (0, 0), (1 - math.cos(0.6), math.sin(0.6))),
        "bilge end": ((0, 0), (math.sin(0.7), 1 - math.cos(0.7)), (math.sin(1.4), 1 - math.cos(1.4))),
        "spline end": ((0, 0), (0.1, 0.5), (0.3, 1)), "spline through": ((-0.2, -1), (0, 0), (0.2, 1)),
    }[kind]
    points = [place(*point) for point in (points[::-1] if back else points)]
    if kind.startswith("line"):
        return model.add_line(*points)
    return model.add_spline(points[0], points[1:-1], points[-1]) if kind.startswith("spline") else model.add_arc(*points)


@pytest.mark.parametrize("back", (False, True))
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape, sides", (("hole", 2), ("hole", 4), ("round plate", 3), ("round plate", 4)))
def test_contact_ends_at_the_rim(shape, sides, kind, back):
    """In the middle of a chord, at shares of the chord's distance from the rim, on both sides of it."""

    for radius in (0.05, 5.0):
        chord = radius * (1 - math.cos(math.pi / sides / 16))
        angle = math.pi / sides / 8 * 2.5
        for share in (-0.9, -0.05, 0.05, 0.5, 0.9, 1.1):
            away = radius - share * chord
            model, face = _plate(shape, radius, sides)
            # A bilge runs over the opening or off the plate, so that its flat start has no other contact.
            heading = angle + (math.pi if shape == "hole" else 0.0) if kind == "bilge end" else angle + math.pi / 2
            edge = _edge(model, kind, (away * math.cos(angle), away * math.sin(angle)), heading, radius, back)
            result = query_intersection(model, ("edge", edge), ("face", face))
            on_plate = (share < 0) == (shape == "hole")
            # Rounding can let a bilge dip through the plane beside its end: two contacts at one place, as elsewhere.
            most = 2 if kind == "bilge end" else 1
            assert result.classified and on_plate <= len(result.components) <= most * on_plate, (radius, share)


@pytest.mark.parametrize("kind", ("line end", "line through", "arc end", "spline through"))
@pytest.mark.parametrize("shape", ("hole", "round plate"))
def test_rim_is_followed_to_the_tolerance(shape, kind):
    for off, touching in ((-5, True), (0.5, True), (30, False)):
        model, face = _plate(shape, 0.5, 4)
        angle = math.pi / 4 / 8 * 2.5
        away = 0.5 + off * (1e-9 if kind.startswith("line") else 1e-8) * (-1 if shape == "hole" else 1)
        edge = _edge(model, kind, (away * math.cos(angle), away * math.sin(angle)), angle + math.pi / 2, 0.5)
        result = query_intersection(model, ("edge", edge), ("face", face))
        assert result.classified and len(result.components) == touching, off


@pytest.mark.parametrize("kind", ("line end", "line through", "arc end", "spline through"))
def test_elliptic_hole(kind):
    parameter = math.pi / 4 / 8 * 2.5
    for share, touching in ((-0.5, True), (0.5, False)):
        model, face = _plate("hole", 1.0, 4, flat=0.6)
        scale = 1 - share * (1 - math.cos(math.pi / 4 / 16))
        at = scale * math.cos(parameter), 0.6 * scale * math.sin(parameter)
        result = query_intersection(model, ("edge", _edge(model, kind, at, 1.0, 1.0)), ("face", face))
        assert result.classified and len(result.components) == touching


@pytest.mark.parametrize("kind", KINDS)
def test_plate_that_takes_its_shape_from_its_edges(kind):
    angle = math.pi / 4 / 8 * 2.5
    for share, touching in ((-0.5, True), (0.5, False)):
        model, face = _plate("hole", 0.5, 4, support="patch")
        away = 0.5 - share * 0.5 * (1 - math.cos(math.pi / 4 / 16))
        heading = angle + (math.pi if kind == "bilge end" else math.pi / 2)
        edge = _edge(model, kind, (away * math.cos(angle), away * math.sin(angle)), heading, 0.5)
        result = query_intersection(model, ("edge", edge), ("face", face))
        assert result.classified and len(result.components) == touching


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("shape", ("hole", "round plate"))
def test_connect_goes_by_the_rim(shape, kind):
    angle = math.pi / 4 / 8 * 2.5
    for share in (-0.5, 0.5):
        model, face = _plate(shape, 0.5, 4)
        away = 0.5 - share * 0.5 * (1 - math.cos(math.pi / 4 / 16))
        heading = angle + (math.pi if shape == "hole" else 0.0) if kind == "bilge end" else angle + math.pi / 2
        edge = _edge(model, kind, (away * math.cos(angle), away * math.sin(angle)), heading, 0.5)
        member = model.add_member([edge])
        plan = plan_imprint(model, ("member", member), ("face", face), policy="connect")
        if (share < 0) == (shape == "hole"):
            apply_imprint(model, plan, policy="connect")
            assert len(model.attachments) == 1
        else:
            assert not plan.result.components
            with pytest.raises(GeometryError):
                apply_imprint(model, plan, policy="connect")


@pytest.mark.parametrize("radius, sides, place, heading, size", (
    (3.0, 3, (2.280270344766509, -1.9463330036159392), 0.4, 2.0), (3.0, 4, (2.706891067746404, 1.293342071341826), 2.0, 2.0),
    (0.05, 3, (0.040258393109384644, -0.029648276210556653), 5.0, 0.05)))
def test_member_that_ends_between_a_rim_and_its_chord_is_never_left_loose_without_an_error(
        radius, sides, place, heading, size):
    """The planner still goes by the sampled polygon, so it may not place such a contact."""

    for step in range(8):
        for back in (False, True):
            model, face = _plate("round plate", radius, sides)
            edge = _edge(model, "bilge end", place, heading + step * math.pi / 4, size, back)
            result = query_intersection(model, ("edge", edge), ("face", face))
            assert result.classified and result.components
            assert "plate_contact_within_tolerance" in result.diagnostics
            member = model.add_member([edge])
            try:
                apply_imprint(model, plan_imprint(model, ("member", member), ("face", face), policy="connect"),
                              policy="connect")
            except (GeometryError, DegenerateArcError):         # the second: an end split off too close, as inside a plate
                assert not model.attachments
            else:
                assert model.attachments


def test_curve_in_the_plane_across_a_round_hole_stops_at_the_rim():
    for spline in (False, True):
        model, face = _plate("hole", 0.5, 4)
        ends = [model.add_point(x, 0.02, 0) for x in (-1.0, 1.0)]
        edge = model.add_spline(ends[0], [model.add_point(0, 0.02, 0)], ends[1]) if spline else model.add_line(*ends)
        result = query_intersection(model, ("edge", edge), ("face", face))
        rim = math.sqrt(0.25 - 0.02 ** 2)
        spans = [(-1 + 2 * item.first_parameter_range.lower, -1 + 2 * item.first_parameter_range.upper)
                 for item in result.components]
        assert np.allclose(spans, [(-1, -rim), (rim, 1)], atol=1e-7)


def _notched(corners, place=lambda *at: at, surface=None):
    """A plate with a round notch of radius 1. Without a stored plane, and with these corners, its patch folds over the notch.

    The kernel takes the four sharpest turns for corners. Here six are equal, so that rounding chooses.
    """

    model = GeometryModel()
    places = [(-1, 0), (0, 1), (1, 0), (3, 0), (3, 3), (-3, 3), (-3, 0)]
    points = [model.add_point(*place(*at, 0)) for at in places]
    lines = [model.add_line(one, other) for one, other in zip(points[2:], points[3:] + points[:1])]
    return model, model.add_face([model.add_arc(*points[:3]), *lines], corners=corners, surface=surface)


@pytest.mark.parametrize("corners, surface", (((0, 1, 4, 5), None), ((0, 3, 4, 5), None), ((1, 2, 3, 4), None),
                                              (None, Plane((-3, 0, 0), (6, 0, 0), (0, 3, 0)))))
def test_member_through_an_open_notch_does_not_meet_the_plate(corners, surface):
    wrong = []
    for angle in (0.6, 1.2, 1.9, 2.6):
        for out, there in ((-1e-6, True), (1e-6, False), (1e-3, False), (0.1, False)):
            model, face = _notched(corners, surface=surface)
            at = (1 - out) * math.cos(angle), (1 - out) * math.sin(angle)
            edge = model.add_line(model.add_point(*at, -1), model.add_point(*at, 1))
            result = query_intersection(model, ("edge", edge), ("face", face))
            if result.classified and bool(result.components) != there:
                wrong.append((angle, out))
    assert not wrong


@pytest.mark.parametrize("shift, turn, at", (
    ((0, 0, 0), (-1, 1), (-3, 0.7)), ((0, 0, 0), (-1, -1), (-3, 0.7)), ((1.37, -2.6, 0.9), (-1, 1), (-3, 0.7)),
    ((1.37, -2.6, 0.9), (1, -1), (0.7, 3)), ((1.37, -2.6, 0.9), (1, 1), (math.cos(1), math.sin(1)))))
def test_arc_that_ends_on_a_side_of_a_notched_plate_is_attached(shift, turn, at):
    """Rounding must not decide on which side of the side the end is: a side is material."""

    def place(x, y, z):
        return shift[0] + turn[0] * x, shift[1] + turn[1] * y, shift[2] + z

    model, face = _notched((1, 2, 3, 4), place)
    member = model.add_member([model.add_arc(*(model.add_point(*place(at[0] + x, at[1] + y, z)) for x, y, z in (
        (0, 0, 0), (0.12, -0.03, 0.35), (0.14, 0.07, 0.7))))])
    apply_imprint(model, plan_imprint(model, ("member", member), ("face", face), policy="connect"), policy="connect")
    assert len(model.attachments) == 1


@pytest.mark.parametrize("out", (0.0, 3e-10, 5e-9, -5e-9, 3e-8, 1e-6))
@pytest.mark.parametrize("shape", ("hole", "round plate"))
def test_almost_straight_arc_that_ends_at_the_rim(shape, out):
    """The kernel draws such an arc off its circle, so it has no search at the sides: its samples go by the tolerance."""

    for angle in np.linspace(0.1, 6.1, 7):
        model, face = _plate(shape, 1.0, 4)
        radial = np.array((math.cos(angle), math.sin(angle), 0))
        end = radial * (1 - out if shape == "hole" else 1 + out)
        arc = model.add_arc(*(model.add_point(*map(float, end + at)) for at in (
            np.zeros(3), np.array((0, 0, 0.5)) + np.cross(radial, (0, 0, 1)) / 8 / 3000, np.array((0, 0, 1)))))
        assert model.arc_frame(arc).radius > 2000
        result = query_intersection(model, ("edge", arc), ("face", face))
        assert result.classified and bool(result.components) == (out <= 1e-8), angle
        assert out <= 0 or not result.components or "plate_contact_within_tolerance" in result.diagnostics


def test_plate_with_a_spline_side():
    """The side bulges out by up to 0.002 more than its chords."""

    for out in (-1e-3, -1e-6, 5e-9, 1e-6, 1e-3):
        model = GeometryModel()
        points = [model.add_point(x, y, 0) for x, y in ((1, -1), (1.6, -0.3), (1.6, 0.3), (1, 1), (-1, 1), (-1, -1))]
        side = model.add_spline(points[0], points[1:3], points[3])
        lines = [model.add_line(points[k], points[(k + 1) % 6]) for k in (3, 4, 5)]
        face = model.add_face([side, *lines], surface=Plane((-1, -1, 0), (3, 0, 0), (0, 2, 0)))
        tangent = model.edge_tangent(side, 7.5 / 16)
        at = model.evaluate_edge_many(side, (7.5 / 16,))[0] + out * np.cross(tangent, (0, 0, 1)) / np.linalg.norm(tangent)
        for along in ((0, 0, 1), (0.2, 0.1, 1)):
            edge = model.add_line(model.add_point(*map(float, at)), model.add_point(*map(float, at + along)))
            result = query_intersection(model, ("edge", edge), ("face", face))
            assert result.classified and bool(result.components) == (out < 1e-8), out


@pytest.mark.parametrize("shape", ("hole", "round plate"))
def test_line_range_edge_has_the_contacts_of_a_straight_one(shape):
    """Its contacts are not proved against the plane, so that its samples go by the tolerance."""

    for angle in np.linspace(0.1, 6.1, 5):
        for out in (0.0, 3e-10, 5e-9, -5e-9, 3e-8, 1e-6):
            model, face = _plate(shape, 1.0, 4)
            distance = 1 - out if shape == "hole" else 1 + out
            ends = [(distance * math.cos(angle), distance * math.sin(angle), 0.0)]
            ends.append((ends[0][0] + 0.1, ends[0][1], 1.0))
            edge = model.add_curve(*(model.add_point(*end) for end in ends), LineRange(*ends))
            result = query_intersection(model, ("edge", edge), ("face", face))
            assert result.classified and bool(result.components) == (out <= 1e-8), (angle, out)
            assert out <= 0 or not result.components or "plate_contact_within_tolerance" in result.diagnostics
