"""A line, spline, arc or elliptic arc against a cylinder or cone face: contacts are proved, not sampled (decision 267).

The samples stepped over narrow tubes, shallow dips and touches, and reported a tangential end several ways. Expected
places come from the construction: the axis is x, the ring angle is measured from y towards z.
"""

from __future__ import annotations

import dataclasses
import math
import sys
from fractions import Fraction

import numpy as np
import pytest

from anygeometry import GeometryModel
from anygeometry import _curve_quadric_contacts as contacts
from anygeometry import _quadric_side_margin
from anygeometry import curved_intersections
from anygeometry.entities import OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.intersections import query_intersection
from anygeometry.line_ranges import LineRange
from anygeometry.surfaces import Cone, Cylinder

TOLERANCE = 1.0e-8


class Panel:
    """A 120 degree panel of a tube, 1 m long, its middle on top; a cone narrows to 0.8 of the radius."""

    def __init__(self, kind, radius=1.0, hole=None, high=None):
        self.model = model = GeometryModel()
        self.radius, self.slope = radius, -0.2 * radius if kind == "cone" else 0.0
        self.low, self.high = math.pi / 6, high or 5 * math.pi / 6
        frame = (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)
        sweep = self.high - self.low
        support = (Cylinder(*frame, radius, 1.0, self.low, sweep) if kind == "cylinder"
                   else Cone(*frame, radius, 0.8 * radius, 1.0, self.low, sweep))
        self.face = model.add_face_from_loop(self.loop(0.0, 1.0, self.low, self.high), surface=support)
        if hole:
            loop = self.loop(*hole)
            model._put_entity("face", dataclasses.replace(model.faces[self.face], holes=(tuple(loop),)))

    def loop(self, x0, x1, a0, a1):
        corners = [self.add(self.on(*at)) for at in ((x0, a0), (x1, a0), (x1, a1), (x0, a1))]
        middle = (a0 + a1) / 2
        edges = (self.model.add_line(corners[0], corners[1]),
                 self.model.add_arc(corners[1], self.add(self.on(x1, middle)), corners[2]),
                 self.model.add_line(corners[2], corners[3]),
                 self.model.add_arc(corners[3], self.add(self.on(x0, middle)), corners[0]))
        return [OrientedEdge(edge, True) for edge in edges]

    def add(self, point):
        return self.model.add_point(*map(float, point))

    def on(self, x, angle, height=0.0):
        """The point at a height above the surface, square to it."""

        lean = math.hypot(1.0, self.slope)
        rho = self.radius + self.slope * x + height / lean
        return np.array((x - height * self.slope / lean, rho * math.cos(angle), rho * math.sin(angle)))

    def curve(self, kind, path, reverse=False):
        first, middle, last = (np.asarray(path(t)) for t in (0.0, 0.5, 1.0))
        if reverse:
            first, last = last, first
        if kind == "straight":
            return self.model.add_line(self.add(first), self.add(last))
        if kind == "arc":
            return self.model.add_arc(self.add(first), self.add(middle), self.add(last))
        if kind == "spline":
            return self.model.add_spline(self.add(first), [self.add(2 * middle - (first + last) / 2)], self.add(last))
        half, chord = 0.7, (first + last) / 2
        across = (middle - chord) / (1 - math.cos(half))
        ellipse = EllipticArc(tuple(middle - across), tuple(across), tuple((last - first) / (2 * math.sin(half))),
                              -half, 2 * half)
        return self.model.add_curve(*(self.add(point) for point in ellipse.evaluate((0.0, 1.0))), ellipse)

    def runout(self, kind, foot, along, up, reverse=False):
        """A curve that leaves ``foot`` exactly along ``along`` and bends towards ``up``."""

        if kind == "spline":
            return self.curve(kind, lambda t: foot + 0.4 * t * along + 0.3 * t * t * up, reverse)
        wide, turn = (0.3, 1.0) if kind == "arc" else (0.4, 1.2)
        if kind == "arc":
            return self.curve(kind, lambda t: foot + wide * (math.sin(turn * t) * along + (1 - math.cos(turn * t)) * up),
                              reverse)
        start, sweep = (turn, -turn) if reverse else (0.0, turn)
        ellipse = EllipticArc(tuple(foot + 0.25 * up), tuple(-0.25 * up), tuple(wide * along), start, sweep)
        return self.model.add_curve(*(self.add(point) for point in ellipse.evaluate((0.0, 1.0))), ellipse)

    def ask(self, edge):
        return query_intersection(self.model, ("edge", edge), ("face", self.face))


# A spline against a cylinder has a route of its own.
CURVED = [("cylinder", "arc"), ("cylinder", "ellipse"), ("cone", "arc"), ("cone", "ellipse"), ("cone", "spline")]
ALL = [("cylinder", "straight"), ("cone", "straight"), *CURVED]


def stations(result):
    return [component.first_parameter[0] for component in result.components]


@pytest.mark.parametrize("kind", ["cylinder", "cone"])
@pytest.mark.parametrize("start", np.linspace(0.31, 0.32, 9))
def test_a_long_line_through_a_narrow_tube_crosses_it_twice(kind, start):
    panel = Panel(kind, radius=0.1)
    height, length = 0.06, 40.0
    edge = panel.model.add_line(panel.add((0.5, -start * length, height)), panel.add((0.5, (1 - start) * length, height)))
    result = panel.ask(edge)
    half = math.sqrt((panel.radius + panel.slope * 0.5) ** 2 - height ** 2)
    assert result.kind.value == "cross"
    assert stations(result) == pytest.approx([start - half / length, start + half / length], abs=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("depth", [0.0, 0.5e-8, -0.5e-8])
@pytest.mark.parametrize("kind, curve", CURVED)
def test_a_touch_is_one_tangent(kind, curve, depth, reverse):
    # Along the ruling the surface is straight, so the curve's own bend is its height.
    panel = Panel(kind)
    along = (panel.on(1.0, 1.5) - panel.on(0.0, 1.5)) / np.linalg.norm(panel.on(1.0, 1.5) - panel.on(0.0, 1.5))
    up = panel.on(0.5, 1.5, 1.0) - panel.on(0.5, 1.5)
    result = panel.ask(panel.curve(curve, lambda t: panel.on(0.5, 1.5, -depth) + 0.6 * (t - 0.5) * along
                                   + 0.4 * (t - 0.5) ** 2 * up, reverse))
    assert result.kind.value == "tangent"
    assert stations(result) == pytest.approx([0.5], abs=1e-9)


@pytest.mark.parametrize("kind, curve", CURVED)
@pytest.mark.parametrize("off, expected", [(-3e-8, "disjoint"), (3e-8, "cross")])
def test_beyond_the_tolerance_a_touch_is_clear_or_two_crossings(kind, curve, off, expected):
    panel = Panel(kind)
    along = (panel.on(1.0, 1.5) - panel.on(0.0, 1.5)) / np.linalg.norm(panel.on(1.0, 1.5) - panel.on(0.0, 1.5))
    up = panel.on(0.5, 1.5, 1.0) - panel.on(0.5, 1.5)
    result = panel.ask(panel.curve(curve, lambda t: panel.on(0.5, 1.5, -off) + 0.6 * (t - 0.5) * along
                                   + 0.4 * (t - 0.5) ** 2 * up))
    assert result.kind.value == expected and len(result.components) == (0 if expected == "disjoint" else 2)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("kind, curve", CURVED)
@pytest.mark.parametrize("angle", [0.9, 1.3, 1.7])
def test_a_tangential_end_is_one_touch_point_in_both_directions(kind, curve, angle, reverse):
    panel = Panel(kind)
    ring = np.array((0.0, -math.sin(angle), math.cos(angle)))
    up = panel.on(0.5, angle, 1.0) - panel.on(0.5, angle)
    result = panel.ask(panel.runout(curve, panel.on(0.5, angle), ring, up, reverse))
    assert result.kind.value == "touch_point"
    assert stations(result) == pytest.approx([1.0 if reverse else 0.0], abs=1e-9)


@pytest.mark.parametrize("kind, curve", ALL)
@pytest.mark.parametrize("corner", [(0.0, 0), (1.0, 0), (0.0, 1), (1.0, 1), (0.0, 0.5), (0.5, 0)])
def test_an_end_on_a_side_or_corner_is_one_touch_point(kind, curve, corner):
    panel = Panel(kind)
    angle = panel.low + corner[1] * (panel.high - panel.low)
    up = panel.on(corner[0], angle, 1.0) - panel.on(corner[0], angle)
    result = panel.ask(panel.curve(curve, lambda t: panel.on(corner[0], angle) + 0.4 * t * up + 0.05 * t * t * np.ones(3)))
    assert (result.kind.value, stations(result)) == ("touch_point", [0.0])


@pytest.mark.parametrize("beside", [1e-3, 1e-2])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_a_line_that_passes_the_surface_beside_the_face_only_grazes_it(kind, beside):
    # It nears the surface along the ruling and goes through it beyond the end of the panel.
    panel = Panel(kind)
    first, last = panel.on(0.4, 1.5, 0.3e-8 * (0.6 + beside) / beside), panel.on(1.0 + beside, 1.5)
    ruling = last - panel.on(0.4, 1.5)
    edge = panel.model.add_line(panel.add(first), panel.add(first + 1.2 * (last - first)))
    result = panel.ask(edge)
    inside = 0.6 / np.linalg.norm(ruling) * np.linalg.norm(ruling) / (0.6 + beside) / 1.2
    assert result.kind.value == "tangent" and len(result.components) == 1
    assert stations(result)[0] <= inside + 1e-6


@pytest.mark.parametrize("kind, curve", ALL)
def test_a_hole_is_no_material(kind, curve):
    panel = Panel(kind, hole=(0.4, 0.6, 1.3, 1.8))
    for x, angle, expected in ((0.5, 1.5, "disjoint"), (0.5, 1.0, "cross"), (0.4 - 1e-6, 1.5, "cross"),
                               (0.4 + 1e-6, 1.5, "disjoint"), (0.5, 1.8 + 1e-6, "cross"), (0.5, 1.8 - 1e-6, "disjoint")):
        up = panel.on(x, angle, 1.0) - panel.on(x, angle)
        side = np.array((0.0 if curve == "straight" else 0.05, 0.0, 0.0))
        result = panel.ask(panel.curve(curve, lambda t: panel.on(x, angle) + 0.4 * (t - 0.5) * up
                                       + (t - 0.5) ** 2 * side))
        assert result.kind.value == expected, (x, angle)


def test_a_line_that_passes_just_beside_the_face_is_refused():
    # It goes through the surface 2 tolerances beyond the panel's end, and is already 0.9 tolerances from the end there.
    panel = Panel("cylinder")
    foot = panel.on(1.0 + 2.0 * TOLERANCE, 1.5)
    run = np.array((1.0, 0.0, 0.0)) + 0.5 * (panel.on(0.5, 1.5, 1.0) - panel.on(0.5, 1.5))
    result = panel.ask(panel.model.add_line(panel.add(foot - 0.3 * run), panel.add(foot + 0.2 * run)))
    assert result.kind.value == "unclassified"
    assert result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED


@pytest.mark.parametrize("slant", [0.0, 1e-3, 3e-3, 0.1])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_an_end_on_a_side_that_leaves_it_slowly_is_one_touch_point(kind, slant):
    # The arc starts on the panel's end, tangential to the surface, and leaves that end at a small angle.
    panel = Panel(kind)
    angle = 1.4
    up, ring = panel.on(0.0, angle, 1.0) - panel.on(0.0, angle), np.array((0.0, -math.sin(angle), math.cos(angle)))
    generator = np.cross(ring, up)
    generator *= np.sign(generator[0]) / np.linalg.norm(generator)
    along = math.cos(slant) * ring + math.sin(slant) * generator
    result = panel.ask(panel.runout("arc", panel.on(0.0, angle), along, up))
    assert (result.kind.value, stations(result)) == ("touch_point", [0.0])


@pytest.mark.parametrize("kind, curve", ALL)
def test_clear_is_proved_without_samples(kind, curve, monkeypatch):
    def sampled(*_arguments):
        raise AssertionError("sampled")

    panel = Panel(kind)
    ring = np.array((0.0, -math.sin(1.5), math.cos(1.5)))
    up = panel.on(0.5, 1.5, 1.0) - panel.on(0.5, 1.5)
    # Inside the tube, so that the two boxes overlap.
    path = (lambda t: panel.on(0.5, 1.5, -0.2) + 0.3 * (t - 0.4) * ring - 0.05 * (t - 0.4) ** 2 * up)
    edge = panel.curve(curve, path)
    monkeypatch.setattr(curved_intersections, "_curve_surface_samples", sampled)
    result = panel.ask(edge)
    assert result.kind.value == "disjoint"
    points = np.asarray(panel.model.evaluate_edge_many(edge, np.linspace(0, 1, 201)))
    rho = np.hypot(points[:, 1], points[:, 2])
    nearest = float(np.min(panel.radius + panel.slope * points[:, 0] - rho)) / math.hypot(1.0, panel.slope)
    assert 0.0 < result.certificate.separation_bound <= nearest


def test_an_ordinary_crossing_keeps_its_sampled_numbers(monkeypatch):
    for kind, curve in ALL:
        panel = Panel(kind)
        up = panel.on(0.5, 1.4, 1.0) - panel.on(0.5, 1.4)
        edge = panel.curve(curve, lambda t: panel.on(0.5, 1.4) + 0.5 * (t - 0.43) * up + 0.03 * t * t * np.ones(3))
        proved = panel.ask(edge)
        with monkeypatch.context() as patch:
            patch.setattr(curved_intersections, "quadric_contacts", lambda *_arguments: None)
            sampled = panel.ask(edge)
        assert proved.kind.value == "cross" and proved == sampled


def test_the_seam_of_the_support_is_no_side():
    # A notched panel on a full-turn support whose seam runs through its middle.
    model, half = GeometryModel(), math.radians(36.0)
    support = Cylinder((0.0, 0.0, -1.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), 1.0, 3.0)
    at = lambda angle, z: model.add_point(math.cos(angle), math.sin(angle), z)
    corners = [at(-half, 0.2 - 0.1 * math.cos(half)), at(half, 0.2 - 0.1 * math.cos(half)),
               at(half, 0.8 + 0.1 * math.cos(half)), at(-half, 0.8 + 0.1 * math.cos(half))]
    low = model.add_curve(corners[0], corners[1], EllipticArc((0, 0, 0.2), (1, 0, -0.1), (0, 1, 0), -half, 2 * half))
    high = model.add_curve(corners[3], corners[2], EllipticArc((0, 0, 0.8), (1, 0, 0.1), (0, 1, 0), -half, 2 * half))
    face = model.add_face((low, model.add_line(corners[1], corners[2]), high, model.add_line(corners[3], corners[0])),
                          corners=(0, 1, 2, 3), surface=support)
    for angle in (0.0, 1e-9, -1e-9, 1e-3, -0.3):
        out = np.array((math.cos(angle), math.sin(angle), 0.0))
        ring = np.array((-math.sin(angle), math.cos(angle), 0.0))
        foot = out + (0.0, 0.0, 0.5)
        arc = model.add_arc(*(model.add_point(*(foot + 0.4 * (t - 0.5) * ring + 0.4 * (t - 0.5) ** 2 * out))
                              for t in (0.0, 0.5, 1.0)))
        result = query_intersection(model, ("edge", arc), ("face", face))
        assert (result.kind.value, stations(result)) == ("tangent", pytest.approx([0.5], abs=1e-9))


def sector(tip_first):
    """A cone face from its tip to a ring; the axis points away from the tip, or towards it."""

    model = GeometryModel()
    axis = 1.0 if tip_first else -1.0
    at = lambda z, angle: model.add_point(z * math.cos(angle), z * math.sin(angle), z)
    tip, first, last = model.add_point(0, 0, 0), at(1.0, 0.2), at(1.0, 2.2)
    arc = model.add_arc(first, at(1.0, 1.2), last)
    angles = (0.2, 2.0) if tip_first else (2.0 * math.pi - 2.2, 2.0)
    support = (Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0.0, 1.0, 1.0, *angles) if tip_first
               else Cone((0, 0, 1), (0, 0, axis), (1, 0, 0), 1.0, 0.0, 1.0, *angles))
    face = model.add_face_from_loop([OrientedEdge(model.add_line(tip, first), True), OrientedEdge(arc, True),
                                     OrientedEdge(model.add_line(last, tip), True)], surface=support)
    return model, face


@pytest.mark.parametrize("tip_first", [True, False])
@pytest.mark.parametrize("height, angle", [(0.3, 0.7), (0.5, 1.2), (0.7, 2.0)])
def test_a_face_that_reaches_the_tip_is_crossed_whichever_way_the_axis_points(tip_first, height, angle):
    model, face = sector(tip_first)
    foot = height * np.array((math.cos(angle), math.sin(angle), 1.0))
    normal = np.array((math.cos(angle), math.sin(angle), -1.0))
    edge = model.add_line(model.add_point(*(foot - 0.1 * normal)), model.add_point(*(foot + 0.2 * normal)))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert (result.kind.value, stations(result)) == ("cross", pytest.approx([1.0 / 3.0], abs=1e-9))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("height", [0.5e-8, 0.9e-8, -0.5e-8])
@pytest.mark.parametrize("inside", [2e-8, 3e-8, 3e-7])
@pytest.mark.parametrize("start, end, length", [(0.2, 1.2, 0.2), (1.2, 0.2, 0.2), (0.5, 1.5, 0.02)])
def test_a_touch_next_to_the_end_of_a_steep_cone_is_found(start, end, length, inside, height, reverse):
    # Square to such a surface is nearly along the axis, so the foot of a point has another height than the point.
    model, slope = GeometryModel(), (end - start) / length
    lean = math.hypot(1.0, slope)
    small = 0.0 if start < end else length
    inwards = 1.0 if start < end else -1.0
    ring = lambda x, angle: model.add_point(x, (start + slope * x) * math.cos(angle), (start + slope * x) * math.sin(angle))
    corner = [ring(0.0, 0.5), ring(length, 0.5), ring(length, 2.5), ring(0.0, 2.5)]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], ring(length, 1.5), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], ring(0.0, 1.5), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cone(
        (0, 0, 0), (1, 0, 0), (0, 1, 0), start, end, length, 0.5, 2.0))
    x = small + inwards * inside / lean
    out = np.array((0.0, math.cos(1.5), math.sin(1.5)))
    foot = np.array((x, 0.0, 0.0)) + (start + slope * x) * out
    normal = (out - np.array((slope, 0.0, 0.0))) / lean
    side = np.array((0.0, -math.sin(1.5), math.cos(1.5)))
    points = [foot + height * normal + t * side for t in (-0.1, 0.1)]
    edge = model.add_line(*(model.add_point(*point) for point in (points[::-1] if reverse else points)))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert (result.kind.value, stations(result)) == ("tangent", pytest.approx([0.5], abs=1e-6))


@pytest.mark.parametrize("sweep, place", [(3.0, 0.5), (3.9, 0.5), (5.0, 1.0 / 3.0), (5.0, 2.0 / 3.0)])
@pytest.mark.parametrize("off, expected", [(0.0, "tangent"), (5e-9, "tangent"), (-5e-9, "tangent"), (-3e-8, "cross"),
                                           (3e-8, "disjoint")])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
@pytest.mark.parametrize("curve", ["arc", "ellipse"])
def test_a_long_arc_that_touches_where_it_is_divided(kind, curve, sweep, place, off, expected):
    # Arcs over 2 rad are treated in pieces; these touch exactly where two pieces meet.
    panel = Panel(kind)
    foot, up = panel.on(0.5, 1.5, off), panel.on(0.5, 1.5, 1.0) - panel.on(0.5, 1.5)
    along = panel.on(1.0, 1.5) - panel.on(0.0, 1.5)
    along /= np.linalg.norm(along)
    at = lambda t: foot + 0.2 * (math.sin(sweep * (t - place)) * along + (1.0 - math.cos(sweep * (t - place))) * up)
    if curve == "arc":
        edge = panel.model.add_arc(*(panel.add(at(t)) for t in (0.0, 0.45, 1.0)))
    else:
        start = -sweep * place
        ellipse = EllipticArc(tuple(foot + 0.15 * up), tuple(-0.15 * up), tuple(0.2 * along), start, sweep)
        edge = panel.model.add_curve(*(panel.add(point) for point in ellipse.evaluate((0.0, 1.0))), ellipse)
    result = panel.ask(edge)
    assert result.kind.value == expected
    assert len(result.components) == {"tangent": 1, "cross": 2, "disjoint": 0}[expected]


@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_a_curve_that_follows_a_round_side_is_refused_in_bounded_work(kind, monkeypatch):
    # The ring of the panel's end, moved 3 tolerances sideways, is within tolerance of that end over about 0.7 rad.
    panel, compared = Panel(kind), []
    between = contacts._between

    def counted(one, other, first, last):
        compared.append(len(first))
        return between(one, other, first, last)

    monkeypatch.setattr(contacts, "_between", counted)
    edge = panel.model.add_arc(*(panel.add(panel.on(1.0, angle) + (0.0, 3e-8, 0.0)) for angle in (0.7, 1.5, 2.4)))
    result = panel.ask(edge)
    assert result.kind.value == "unclassified" and result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED
    assert len(compared) <= 10000 and sum(compared) <= 2 * contacts._Sides.MOST_WORK


@pytest.mark.parametrize("domain", [(0, 1), (Fraction(1, 7), Fraction(5, 6)), (Fraction(5, 6), Fraction(1, 7))])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_a_part_of_a_line_is_treated_as_a_line(kind, domain):
    panel = Panel(kind, radius=0.1)
    height, length = 0.06, 40.0
    first, last = (0.5, -0.313 * length, height), (0.5, 0.687 * length, height)
    part = LineRange(first, last, domain)
    edge = panel.model.add_curve(*(panel.add(point) for point in part.evaluate((0.0, 1.0))), part)
    result = panel.ask(edge)
    half = math.sqrt((panel.radius + panel.slope * 0.5) ** 2 - height ** 2)
    places = sorted((0.313 + side * half / length - float(domain[0])) / float(domain[1] - domain[0]) for side in (-1, 1))
    assert (result.kind.value, stations(result)) == ("cross", pytest.approx(places, abs=1e-9))


def test_a_member_does_not_drop_an_undecided_contact_of_one_of_its_curves():
    # One arc follows the panel's end and is refused, the next one crosses the panel.
    panel = Panel("cylinder")
    beside = [panel.add(panel.on(1.0, angle) + (0.0, 3e-8, 0.0)) for angle in (0.7, 1.5, 2.4)]
    middle, last = panel.add(panel.on(0.7, 2.2, 0.15)), panel.add(panel.on(0.5, 1.9, -0.3))
    edges = [panel.model.add_arc(*beside), panel.model.add_arc(beside[-1], middle, last)]
    assert panel.ask(edges[0]).kind.value == "unclassified" and panel.ask(edges[1]).components
    member = panel.model.add_member(edges)
    result = query_intersection(panel.model, ("member", member), ("face", panel.face))
    assert result.kind.value == "unclassified" and contacts.CURVE_QUADRIC_CONTACT_REFUSED in result.diagnostics


def test_a_face_with_many_holes_is_crossed_in_its_clear_material(monkeypatch):
    # The sides far from the curve hardly count as work.
    monkeypatch.setattr(contacts._Sides, "MOST_WORK", 200000)
    panel = Panel("cylinder")
    columns, rows = 10, 10
    holes = tuple(tuple(panel.loop(0.05 + 0.9 * i / columns, 0.05 + 0.9 * (i + 0.6) / columns,
                                   0.6 + 1.9 * j / rows, 0.6 + 1.9 * (j + 0.6) / rows))
                  for i in range(columns) for j in range(rows))
    panel.model._put_entity("face", dataclasses.replace(panel.model.faces[panel.face], holes=holes))
    x, angle = 0.05 + 0.9 * 4.8 / columns, 0.6 + 1.9 * 6.8 / rows
    up = panel.on(x, angle, 1.0) - panel.on(x, angle)
    for kind in ("straight", "arc", "ellipse"):
        bend = 0.0 if kind == "straight" else 0.05
        result = panel.ask(panel.curve(kind, lambda t: panel.on(x, angle) + 0.4 * (t - 0.5) * up
                                       + bend * (t - 0.5) ** 2 * np.array((1.0, 0.0, 0.0))))
        assert (result.kind.value, len(result.components)) == ("cross", 1)


@pytest.mark.parametrize("far", [1.2e5, 1.0e6])
def test_a_crossing_far_from_the_origin_is_reported(far):
    # A model in millimetres, 120 m and 1 km away, where rounding is 1 % and 10 % of the tolerance.
    model, radius = GeometryModel(), 1000.0
    at = lambda x, angle, height=0.0: np.array((far + x, (radius + height) * math.cos(angle),
                                                (radius + height) * math.sin(angle)))
    add = lambda *place: model.add_point(*at(*place))
    low, high = math.pi / 6, 5 * math.pi / 6
    corner = [add(0.0, low), add(1000.0, low), add(1000.0, high), add(0.0, high)]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], add(1000.0, 1.5), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], add(0.0, 1.5), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cylinder(
        (far, 0, 0), (1, 0, 0), (0, 1, 0), radius, 1000.0, low, high - low))
    edge = model.add_arc(add(400.0, 1.4, -200.0), add(520.0, 1.5, 20.0), add(600.0, 1.6, 200.0))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert (result.kind.value, len(result.components)) == ("cross", 1)


@pytest.mark.parametrize("beside, kind", [(2e-7, "cross"), (5e-7, "cross"), (3e-8, "unclassified")])
@pytest.mark.parametrize("mirror", [False, True])
def test_a_shallow_crossing_just_inside_a_side_far_from_the_origin(beside, kind, mirror):
    # 1,000 km away rounding is 9 % of the tolerance. At this slope it moves the crossing by at most 1.5e-7 m along
    # the surface: 2e-7 m inside the side is certain, 3e-8 m is not.
    model, far, low, high = GeometryModel(), 1.0e6, math.pi / 6, 5 * math.pi / 6
    add = lambda x, angle, height=0.0: model.add_point(
        far + x, (1.0 + height) * math.cos(angle), (1.0 + height) * math.sin(angle))
    corner = [add(0.0, low), add(1.0, low), add(1.0, high), add(0.0, high)]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], add(1.0, 1.5), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], add(0.0, 1.5), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cylinder(
        (far, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 1.0, low, high - low))
    angle = low + beside
    up, along = np.array((0.0, math.cos(angle), math.sin(angle))), np.array((0.0, -math.sin(angle), math.cos(angle)))
    ends = [np.array((far + 0.5, 0.0, 0.0)) + up + step * (along - 0.006 * up) for step in (-0.01, 0.01)]
    edge = model.add_line(*(model.add_point(*point) for point in (ends[::-1] if mirror else ends)))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert (result.kind.value, len(result.components)) == (kind, int(kind == "cross"))
    if kind == "cross":
        assert stations(result) == pytest.approx([0.5], abs=1e-5)


@pytest.mark.parametrize("kind", ["cylinder", "cone"])
@pytest.mark.parametrize("inside", [1e-5, 1e-3, 0.3])
def test_a_shallow_crossing_beside_a_round_side(kind, inside):
    # A ring of the surface, moved 3 tolerances sideways, crosses it once and stays within tolerance over 0.7 rad.
    panel = Panel(kind)
    edge = panel.model.add_arc(*(panel.add(panel.on(1.0 - inside, angle) + (0.0, 3e-8, 0.0))
                                 for angle in (0.7, 1.5, 2.4)))
    result = panel.ask(edge)
    assert (result.kind.value, len(result.components)) == ("cross", 1)


@pytest.mark.parametrize("mirror", [False, True])
@pytest.mark.parametrize("far, turn, kind", [
    (0.0, 0.4, "cross"), (1.0e6, 0.4, "cross"), (1.0e6, 0.08, "unclassified"), (3.0e6, 0.25, "unclassified")])
def test_three_shallow_crossings_far_from_the_origin_are_never_counted_as_one(far, turn, kind, mirror):
    # Between its crossings the curve turns at `turn` tolerances from the cone; rounding is up to 0.27 tolerances.
    model, low, high = GeometryModel(), math.pi / 6, 5 * math.pi / 6
    at = lambda x, angle: np.array((far + x, (1.0 - 0.2 * x) * math.cos(angle), (1.0 - 0.2 * x) * math.sin(angle)))
    corner = [model.add_point(*at(*place)) for place in ((0.0, low), (1.0, low), (1.0, high), (0.0, high))]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], model.add_point(*at(1.0, 1.5)), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], model.add_point(*at(0.0, 1.5)), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cone(
        (far, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 0.8, 1.0, low, high - low))
    # (t - 0.3) (t - 0.5) (t - 0.7) has the Bernstein coefficients below and turns at 0.00308.
    normal = np.array((0.2, math.cos(1.4), math.sin(1.4))) / math.hypot(1.0, 0.2)
    level = [-0.105, 0.13166666666666667, -0.13166666666666667, 0.105]
    points = [at(0.3 + 0.4 * t / 3, 1.4) + turn * 1e-8 / 0.00308 * value * normal for t, value in enumerate(level)]
    first, *middle, last = (model.add_point(*point) for point in (points[::-1] if mirror else points))
    result = query_intersection(model, ("edge", model.add_spline(first, middle, last)), ("face", face))
    assert (result.kind.value, len(result.components)) == (kind, 3 if kind == "cross" else 0)


@pytest.mark.parametrize("mirror", [False, True])
def test_two_shallow_dips_along_a_ruling_of_a_steep_cone(mirror):
    # Between the dips the curve rises by 0.04 tolerances while the cone's radius falls by a tenth: the distance turns
    # there, the difference of the squares does not.
    model, low, high = GeometryModel(), math.pi / 6, 5 * math.pi / 6
    at = lambda x, angle: np.array((x, (1.0 - 0.7 * x) * math.cos(angle), (1.0 - 0.7 * x) * math.sin(angle)))
    corner = [model.add_point(*at(*place)) for place in ((0.0, low), (1.0, low), (1.0, high), (0.0, high))]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], model.add_point(*at(1.0, 1.5)), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], model.add_point(*at(0.0, 1.5)), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cone(
        (0, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 0.3, 1.0, low, high - low))
    normal = np.array((0.7, math.cos(1.4), math.sin(1.4))) / math.hypot(1.0, 0.7)
    heights = [3.0, -0.472253, -0.029733, 1.386982, 1.026044, -2.01941, 3.0]
    points = [at(0.03 + 0.94 * index / 6, 1.4) + 1e-8 * value * normal for index, value in enumerate(heights)]
    first, *middle, last = (model.add_point(*point) for point in (points[::-1] if mirror else points))
    result = query_intersection(model, ("edge", model.add_spline(first, middle, last)), ("face", face))
    places = [0.2535, 0.6626] if mirror else [0.3374, 0.7465]
    assert (result.kind.value, stations(result)) == ("tangent", pytest.approx(places, abs=1e-3))


@pytest.mark.parametrize("height, kind", [(0.0, "touch_point"), (0.5, "touch_point"), (0.9, "unclassified")])
def test_an_end_near_the_tolerance_far_from_the_origin(height, kind):
    # Rounding is 27 % of the tolerance: an end 0.9 tolerances above the face may be beyond it.
    model, far, low, high = GeometryModel(), 3.0e6, math.pi / 6, 5 * math.pi / 6
    add = lambda x, angle, up=0.0: model.add_point(far + x, (1.0 + up) * math.cos(angle), (1.0 + up) * math.sin(angle))
    corner = [add(0.0, low), add(1.0, low), add(1.0, high), add(0.0, high)]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], add(1.0, 1.5), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], add(0.0, 1.5), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cylinder(
        (far, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 1.0, low, high - low))
    edge = model.add_line(add(0.5, 1.4, height * 1e-8), add(0.6, 1.4, 0.5))
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert (result.kind.value, len(result.components)) == (kind, int(kind == "touch_point"))


@pytest.mark.parametrize("far, kind", [(0.0, "cross"), (3.0e5, "cross"), (1.0e6, "unclassified")])
def test_a_turn_at_the_tolerance_far_from_the_origin(far, kind):
    # A shallow dip through a cone, a turn 1.037 tolerances above it, and a passage. Rounding is 0.027 tolerances at
    # 300 km and 0.09 at 1,000 km. Whether the curve leaves the tolerance at the turn decides between a dip and two
    # crossings.
    model, low, high = GeometryModel(), math.pi / 6, 5 * math.pi / 6
    at = lambda x, angle, up=0.0: (far + x, (1.0 - 0.2 * x + up) * math.cos(angle), (1.0 - 0.2 * x + up) * math.sin(angle))
    corner = [model.add_point(*at(*place)) for place in ((0.0, low), (1.0, low), (1.0, high), (0.0, high))]
    loop = (model.add_line(corner[0], corner[1]), model.add_arc(corner[1], model.add_point(*at(1.0, 1.5)), corner[2]),
            model.add_line(corner[2], corner[3]), model.add_arc(corner[3], model.add_point(*at(0.0, 1.5)), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cone(
        (far, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 0.8, 1.0, low, high - low))
    # Heights in tolerances, through 3, -0.3, 1.02, 0 and -3 at t = 0, 0.27, 0.5, 0.7 and 1.
    places, wanted = (0.0, 0.27, 0.5, 0.7, 1.0), (3.0, -0.3, 1.02, 0.0, -3.0)
    basis = [[math.comb(4, k) * t ** k * (1 - t) ** (4 - k) for k in range(5)] for t in places]
    heights = np.linalg.solve(np.array(basis), np.array(wanted)) * math.hypot(1.0, 0.2) * 1e-8
    first, *middle, last = (model.add_point(*at(0.05 + 0.9 * index / 4, 1.4, value)) for index, value in enumerate(heights))
    result = query_intersection(model, ("edge", model.add_spline(first, middle, last)), ("face", face))
    assert result.kind.value == kind


def test_samples_that_belong_to_a_proved_contact_need_no_other_inside_test(monkeypatch):
    from anygeometry import curved_intersections as module

    panel, asked = Panel("cone"), []
    inside = module._inside_material_face

    def counted(*arguments):
        asked.append(arguments)
        return inside(*arguments)

    monkeypatch.setattr(module, "_inside_material_face", counted)
    # Within half a tolerance of the cone along its ruling, so nearly every sample is within tolerance.
    normal = panel.on(0.5, 1.4, 1.0) - panel.on(0.5, 1.4)
    bend = lambda t: panel.on(0.2 + 0.6 * t, 1.4) + (0.4e-8 + 0.4 * (t - 0.5) ** 2 * 1e-7) * normal
    result = panel.ask(panel.curve("spline", bend))
    assert result.kind.value == "tangent" and len(asked) == 1


def test_a_proved_contact_that_cannot_be_projected_is_refused_by_name(monkeypatch):
    from anygeometry import curved_intersections as module
    from anygeometry.errors import GeometryError

    panel = Panel("cylinder")
    monkeypatch.setattr(module, "_contact_kind", lambda *arguments, **named: None)

    project = module._support_projection

    def fails(*arguments, **named):
        if sys._getframe(1).f_code.co_name == "_quadric_result":       # the samples are projected as always
            raise GeometryError("no")
        return project(*arguments, **named)

    monkeypatch.setattr(module, "_support_projection", fails)
    result = panel.ask(panel.curve("straight", lambda t: panel.on(0.4, 1.4, 0.5 - t)))
    assert result.kind.value == "unclassified" and result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED


def test_the_work_next_to_a_side_with_only_bounds_is_limited(monkeypatch):
    from anygeometry.nurbs import NurbsCurve

    panel = Panel("cylinder")
    ends = [tuple(map(float, panel.on(x, panel.low))) for x in (0.0, 1.0)]
    model = GeometryModel()
    corner = [model.add_point(*map(float, panel.on(*at))) for at in
              ((0.0, panel.low), (1.0, panel.low), (1.0, panel.high), (0.0, panel.high))]
    loop = (model.add_curve(corner[0], corner[1], NurbsCurve(1, (0.0, 0.0, 1.0, 1.0), ends)),
            model.add_arc(corner[1], model.add_point(*panel.on(1.0, math.pi / 2)), corner[2]),
            model.add_line(corner[2], corner[3]),
            model.add_arc(corner[3], model.add_point(*panel.on(0.0, math.pi / 2)), corner[0]))
    face = model.add_face_from_loop([OrientedEdge(edge, True) for edge in loop], surface=Cylinder(
        (0, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 1.0, panel.low, panel.high - panel.low))
    angle = panel.low + 3e-8
    up = panel.on(0.5, angle, 1.0) - panel.on(0.5, angle)
    edge = model.add_arc(*(model.add_point(*(panel.on(0.5, angle) + (0.4 * (t - 0.5), 0, 0) + 0.4 * (t - 0.5) ** 2 * up))
                           for t in (0.0, 0.5, 1.0)))
    monkeypatch.setattr(contacts._Sides, "MOST_BOXES", 500)
    result = query_intersection(model, ("edge", edge), ("face", face))
    assert result.kind.value == "unclassified" and result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED
    # The side is authored, not an intersection curve: samples do not answer for it.
    with pytest.raises(contacts.CurveQuadricRefusal) as refusal:
        contacts.quadric_contacts(model, edge, face, model.tolerance.length)
    assert type(refusal.value) is contacts.CurveQuadricRefusal


@pytest.mark.parametrize("limit", ["MOST_BOXES", "MOST_WORK"])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_a_face_with_exactly_known_sides_never_falls_back_to_samples(monkeypatch, kind, limit):
    # No box is spent on lines, arcs and rings, and running out of work there stays a refusal.
    panel = Panel(kind, hole=(0.3, 0.6, 1.2, 1.8))
    monkeypatch.setattr(contacts._Sides, limit, 0)
    foot = panel.on(0.5, panel.low)
    up = panel.on(0.5, panel.low, 1.0) - foot
    result = panel.ask(panel.model.add_line(panel.add(foot), panel.add(foot + (0.3, 0, 0) + 0.01 * up)))
    assert not is_sampled(result)
    assert result.kind.value == ("touch_point" if limit == "MOST_BOXES" else "unclassified")


def test_near_the_tip_of_a_cone_nothing_is_called_clear():
    model = GeometryModel()
    at = lambda z, angle: model.add_point(z * math.cos(angle), z * math.sin(angle), z)
    tip, first, last = model.add_point(0, 0, 0), at(1.0, 0.2), at(1.0, 2.2)
    face = model.add_face_from_loop(
        [OrientedEdge(model.add_line(tip, first), True), OrientedEdge(model.add_arc(first, at(1.0, 1.2), last), True),
         OrientedEdge(model.add_line(last, tip), True)],
        surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 0.0, 1.0, 1.0, 0.2, 2.0))
    for height in (0.0, 1e-9, 5e-8):
        edge = model.add_line(model.add_point(-0.7, 0.31, height), model.add_point(0.9, -0.31 * 9 / 7, height))
        assert query_intersection(model, ("edge", edge), ("face", face)).kind.value == "unclassified"


def test_a_spline_of_too_high_degree_is_not_called_clear():
    panel = Panel("cone")
    points = [panel.on(0.5, 1.5, -0.2) + (t - 0.5) * np.array((0.2, 0.3, 0.0))
              for t in np.linspace(0, 1, contacts.MAX_DEGREE + 2)]
    ids = [panel.add(point) for point in points]
    result = panel.ask(panel.model.add_spline(ids[0], ids[1:-1], ids[-1]))
    assert result.kind.value == "unclassified" and result.diagnostics[0] == contacts.CURVE_QUADRIC_CONTACT_REFUSED


def test_the_roots_are_those_of_the_kernel():
    from random import Random

    from anygeometry.analytic_roots import isolate_real_roots

    random = Random(4)
    for _ in range(200):
        polynomial = [Fraction(1)]
        for _ in range(random.randint(1, 4)):
            root = Fraction(random.choice((0.0, 0.5, 1.0, random.uniform(-0.2, 1.2))))
            for _ in range(random.choice((1, 1, 2))):
                polynomial = contacts._times(polynomial, [-root, Fraction(1)])
        lower, upper = random.choice(((Fraction(0), Fraction(1)), (Fraction(1, 7), Fraction(1, 2))))
        expected = isolate_real_roots(polynomial, interval=(lower, upper), tolerance=Fraction(1, 2 ** 70))
        assert contacts._roots(polynomial, lower, upper) == pytest.approx(
            [(root.lower + root.upper) / 2 for root in expected], abs=1e-15)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("place", [0.0006, 0.003, 0.0038, 0.0045, 0.02])
@pytest.mark.parametrize("angle", [math.pi / 6, 0.9])
@pytest.mark.parametrize("kind, curve", ALL)
def test_the_far_wall_of_a_pipe_is_a_contact_of_its_own(kind, curve, angle, place, reverse):
    # A long member that starts on a thin pipe, also on a side of its face, and goes out through another wall.
    panel = Panel(kind, radius=0.15)
    first = panel.on(0.5, angle)
    way = (panel.on(0.5, 2.2) - first) / place
    bend = np.array((0.02 * np.linalg.norm(way), 0.0, 0.0))
    edge = panel.curve(curve, lambda t: first + t * way + 4.0 * t * (1.0 - t) * bend, reverse)

    def height(t):
        x, y, z = panel.model.evaluate_edge_many(edge, [1.0 - t if reverse else t])[0]
        return math.hypot(y, z) - panel.radius - panel.slope * x

    inner, outer = 0.5 * place, 1.5 * place
    assert height(inner) < -1.0e-3 and height(outer) > 1.0e-3
    for _ in range(60):
        middle = 0.5 * (inner + outer)
        inner, outer = (middle, outer) if height(middle) < 0.0 else (inner, middle)
    result = panel.ask(edge)
    assert (result.kind.value, result.certificate.complete) == ("cross", True)
    assert stations(result) == pytest.approx([1.0 - inner, 1.0] if reverse else [0.0, inner], abs=1e-9)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("rise, expected", [(1.0e3, 1), (1.0e4, 2)])
def test_a_touch_near_an_end_is_its_own_only_if_the_curve_leaves_the_face_between(rise, expected, reverse):
    # Along the ruling of a cone: height rise * t * (t - 0.003)^2, at most 4e-6 or 4e-5 before the touch at 0.003.
    panel = Panel("cone")
    powers = [(0.2, 0.0), (0.5, rise * 0.003 ** 2), (0.0, -0.006 * rise), (0.0, rise)]
    controls = [sum(math.comb(row, k) / math.comb(3, k) * np.array(powers[k]) for k in range(row + 1)) for row in range(4)]
    points = [panel.on(along, 1.5, height) for along, height in (controls[::-1] if reverse else controls)]
    edge = panel.model.add_spline(panel.add(points[0]), [panel.add(point) for point in points[1:3]], panel.add(points[3]))
    result = panel.ask(edge)
    places = [0.0, 0.003][:expected]
    assert result.kind.value == ("touch_point" if expected == 1 else "tangent")
    assert stations(result) == pytest.approx(sorted(1.0 - at for at in places) if reverse else places, abs=1e-6)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("where", ["middle", "ring side", "straight side", "corner"])
@pytest.mark.parametrize("radius, bend, turn", [(0.1, 0.3, 1.1), (0.1, 0.5, 0.8), (0.1, 0.5, 1.9)])
def test_a_rounded_arc_that_dips_through_the_pipe_at_its_end_has_one_contact(radius, bend, turn, where, reverse):
    # It should run out of the pipe along the ring, but its other points are rounded to 1 mm.
    panel = Panel("cylinder", radius=radius, high=math.pi / 2 if where in ("straight side", "corner") else None)
    top = np.array((0.0 if where in ("ring side", "corner") else 0.5, 0.0, radius))
    points = [top] + [np.round(top + bend * np.array((0.0, math.sin(at), 1.0 - math.cos(at))), 3)
                      for at in (turn / 2, turn)]
    edge = panel.model.add_arc(*map(panel.add, points[::-1] if reverse else points))
    near = np.linspace(0.0, 1.0 / 256.0, 400)
    path = np.asarray(panel.model.evaluate_edge_many(edge, list(1.0 - near if reverse else near)))
    height = np.hypot(path[:, 1], path[:, 2]) - radius
    assert height.min() < -2.0 * TOLERANCE and height[-1] > 2.0 * TOLERANCE     # through the wall, and back
    result = panel.ask(edge)
    assert result.kind.value == "touch_point"
    assert stations(result) == [1.0 if reverse else 0.0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("holed", [False, True])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_a_flat_secant_from_an_end_has_a_second_contact_if_a_hole_lies_between(kind, holed, reverse):
    # 8 mm along a shell of radius 1 m is never more than 0.009 mm below it, but the hole is 3.2 mm wide.
    wide, start = 0.008 / (0.9 if kind == "cone" else 1.0), 1.2
    panel = Panel(kind, hole=(0.4, 0.6, start + 0.3 * wide, start + 0.7 * wide) if holed else None)
    first = panel.on(0.5, start)
    way = (panel.on(0.5, start + wide) - first) / 0.003
    result = panel.ask(panel.curve("straight", lambda t: first + t * way, reverse))
    places = [0.0, 0.003] if holed else [0.0]
    assert (result.kind.value, result.certificate.complete) == ("cross" if holed else "touch_point", True)
    assert stations(result) == pytest.approx(sorted(1.0 - at for at in places) if reverse else places, abs=1e-9)


@pytest.mark.parametrize("seed", range(20))
def test_the_part_of_a_chord_within_reach_of_a_segment(seed):
    random = np.random.default_rng(seed)
    one, run = random.normal(size=3), random.normal(size=3) * 10.0 ** random.uniform(-4, 1)
    starts = one + random.uniform(0, 1, (40, 1)) * run + random.normal(size=(40, 3)) * 0.1
    ends = starts + random.normal(size=(40, 3)) * 10.0 ** random.uniform(-6, 0, (40, 1))
    ends[:8] = starts[:8] + 0.3 * run       # parallel
    reach = random.uniform(-0.02, 0.4, 40)
    first, last = contacts._along(one, run, starts, ends, reach)
    for share in np.linspace(-0.5, 1.5, 201):
        point = one + share * run
        distance = contacts._between(point, point, starts, ends)
        within = (first <= share) & (share <= last)
        sure = np.abs(distance - reach) > 1.0e-9
        assert np.array_equal(within[sure], (distance <= reach)[sure])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bend", [6.0, 7.0])
def test_a_long_flat_dip_along_a_ring_side_is_one_contact(bend, reverse):
    # An arc in the plane of the ring side that starts 0.0015 too steep into a pipe of radius 4 m, and comes out again.
    panel = Panel("cylinder", radius=4.0)
    along, up = np.array((0.0, 1.0, -0.0015)), np.array((0.0, 0.0015, 1.0))
    path = lambda at: np.array((0.0, 0.0, 4.0)) + bend * (math.sin(at) * along + (1.0 - math.cos(at)) * up)
    points = [path(at) for at in (0.0, 0.2, 0.4)]
    edge = panel.model.add_arc(*map(panel.add, points[::-1] if reverse else points))
    near = np.linspace(0.0, 1.0 / 256.0, 2000)
    places = np.asarray(panel.model.evaluate_edge_many(edge, list(1.0 - near if reverse else near)))
    height = np.hypot(places[:, 1], places[:, 2]) - panel.radius
    back = np.flatnonzero(height < 0.0)[-1]
    assert -0.9e-5 < height.min() < -1.0e-6 and height[-1] > TOLERANCE
    assert np.linalg.norm(places[back] - places[0]) > 5.0e-3
    result = panel.ask(edge)
    assert (result.kind.value, stations(result)) == ("touch_point", [1.0 if reverse else 0.0])


def pipe_joint(radius, brace, degrees):
    from anygeometry import IntersectionBatchPolicy, apply_intersections, plan_intersections
    from anygeometry.generators import cylinder

    model = cylinder(radius, 8.0, origin=(-4.0, 0, 0), axis=(1.0, 0, 0), radial_direction=(0, 1.0, 0),
                     circumferential_segments=4)
    axis = (0, 0, 1.0) if degrees == 90 else (math.cos(math.radians(degrees)), 0, math.sin(math.radians(degrees)))
    model.insert_model(cylinder(brace, 5.0, origin=(0, 0, 0), axis=axis, radial_direction=(0, 1.0, 0),
                                circumferential_segments=4))
    policy = IntersectionBatchPolicy()
    apply_intersections(model, plan_intersections(model, tuple(model.faces), policy=policy), policy=policy)
    return model


@pytest.fixture(scope="module")
def joint():
    """A pipe of radius 1 along x and a brace of radius 0.5 along z, joined; the outer face of the pipe in y, z > 0.

    Its side at the brace is an intersection curve. ``along(t)`` gives a place on it, its direction, the way into the
    material and the normal of the pipe.
    """
    from anygeometry.exact_curves import CylinderIntersectionCurve

    model = pipe_joint(1.0, 0.5, 90)
    found = []
    for identifier, face in model.faces.items():
        sides = [side.edge for side in face.loop if type(model.edges[side.edge].curve) is CylinderIntersectionCurve]
        points = np.concatenate([model.evaluate_edge_many(side.edge, [0.0, 0.5, 1.0]) for side in face.loop])
        if sides and face.surface.radius == 1.0 and points[:, 0].max() > 3.0 and points.mean(axis=0)[1] > 0.0:
            found.append((identifier, sides[0]))
    (face, side), = found

    def along(t):
        place, further = np.asarray(model.evaluate_edge_many(side, [t, t + 1.0e-5]))
        normal = np.array((0.0, *place[1:])) / np.hypot(*place[1:])
        way = further - place
        way -= (way @ normal) * normal
        way /= np.linalg.norm(way)
        inward = np.cross(normal, way)
        return place, way, inward if inward @ (place * (1, 1, 0)) > 0.0 else -inward, normal

    return model, face, along


@pytest.fixture(params=["bound", "boxes"])
def proved(request, monkeypatch):
    """Whether the weld line is known by how its quadrics bend, or by boxes alone, as a side without a finite bound."""

    if request.param == "boxes":
        monkeypatch.setattr(_quadric_side_margin, "forms", lambda curve: None)
    return request.param == "bound"


def ask_joint(joint, edge):
    return query_intersection(joint[0], ("edge", edge), ("face", joint[1]))


def line_or_arc(model, points, reverse):
    ids = [model.add_point(*map(float, point)) for point in (points[::-1] if reverse else points)]
    return model.add_line(*ids) if len(ids) == 2 else model.add_arc(*ids)


def is_sampled(result):
    return contacts.CURVE_QUADRIC_CONTACT_SAMPLED in result.diagnostics


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("aside", [-0.01, 0.0, 0.01])
@pytest.mark.parametrize("place", [0.3, 0.6])
def test_a_member_that_leaves_along_a_weld_line_has_one_contact(joint, proved, place, aside, reverse):
    model, face, along = joint
    foot, way, inward, normal = along(place)
    result = ask_joint(joint, line_or_arc(model, [foot, foot + 2.0 * (way + aside * inward + 0.03 * normal)], reverse))
    assert result.kind.value == "touch_point" and is_sampled(result) is not proved
    assert stations(result) == [1.0 if reverse else 0.0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("beside", [1e-6, 1e-5])
def test_an_end_that_dips_along_a_weld_line(joint, proved, beside, reverse):
    model, face, along = joint
    place, way, inward, normal = along(0.3)
    foot = place + beside * inward
    foot[1:] /= np.hypot(*foot[1:])
    normal = np.array((0.0, *foot[1:]))
    way = way - (way @ normal) * normal
    ahead, up = way - 1.0e-3 * normal, normal + 1.0e-3 * way
    path = lambda at: foot + 2.0 * (math.sin(at) * ahead + (1.0 - math.cos(at)) * up)
    result = ask_joint(joint, line_or_arc(model, [path(at) for at in (0.0, 0.25, 0.5)], reverse))
    end = 1.0 if reverse else 0.0
    assert result.classified and is_sampled(result) is not proved
    if proved:
        assert result.kind.value == "touch_point" and stations(result) == [end]
    else:
        assert end in stations(result)      # and perhaps the same contact a second time


@pytest.mark.parametrize("reverse", [False, True])
def test_a_clear_member_along_a_weld_line_is_called_clear_only_when_proved(joint, proved, reverse):
    # It ends two tolerances outside the material and leaves along the weld line.
    model, face, along = joint
    place, way, inward, normal = along(0.3)
    foot = place - 2.0e-8 * inward
    foot[1:] /= np.hypot(*foot[1:])
    result = ask_joint(joint, line_or_arc(model, [foot, foot + 0.5 * (way + 1.0e-3 * normal)], reverse))
    assert not result.components and not is_sampled(result)
    assert result.kind.value == ("disjoint" if proved else "unclassified")
    assert (contacts.CURVE_QUADRIC_CONTACT_REFUSED in result.diagnostics) is not proved


@pytest.mark.parametrize("outside, kind", [(0.0, "touch_point"), (2.0e-8, "disjoint")])
def test_a_member_query_says_when_its_contact_at_a_weld_line_was_sampled(joint, proved, outside, kind):
    # (A straight member has a route of its own.)
    model, face, along = joint
    place, way, inward, normal = along(0.3)
    foot = place - outside * inward
    foot[1:] /= np.hypot(*foot[1:])
    edge = line_or_arc(model, [foot + t * way + (1.0e-3 * t + 0.02 * t * t) * normal for t in (0.0, 0.25, 0.5)], False)
    result = query_intersection(model, ("member", model.add_member([edge])), ("face", face))
    if proved or not outside:
        assert result.kind.value == kind and stations(result) == ([] if outside else [0.0])
        assert is_sampled(result) is not proved
    else:
        assert not result.classified and not result.components and not is_sampled(result)
        assert contacts.CURVE_QUADRIC_CONTACT_REFUSED in result.diagnostics


@pytest.mark.parametrize("reverse", [False, True])
def test_a_dip_that_leaves_through_the_pipe_beside_a_weld_line_is_not_missed(reverse):
    # It ends on the weld line, dips 0.016 mm into the pipe and leaves it 14 mm inside the material. The samples
    # found only the end, in this direction, and that was certified as complete.
    model = pipe_joint(1.0, 0.4, 45)
    path = [(0.5233830244050788, 0.24620179539180825, 0.9692185903839495),
            (-1.12045324756332, 1.3487561094374398, 0.6825545090266874)]
    edge = line_or_arc(model, path, reverse)
    leaves = 0.009846345869191869
    results = [query_intersection(model, ("edge", edge), ("face", face)) for face in model.faces
               if getattr(model.faces[face].surface, "radius", 0.0) == 1.0]
    found = [result for result in results if len(result.components) == 2]
    assert len(found) == 1 and found[0].kind.value == "cross" and not is_sampled(found[0])
    assert stations(found[0]) == pytest.approx([1.0 - leaves, 1.0] if reverse else [0.0, leaves], abs=1e-9)
    assert not any(is_sampled(result) or not result.classified for result in results)


def test_a_piece_of_an_intersection_curve_stays_within_its_margin():
    from anygeometry.quadric_curves import QuadricIntersectionCurve
    from anygeometry.surfaces import Plane

    def largest_share(curve, count, balls_known=True):
        ends = np.linspace(0.0, 1.0, count + 1)
        points = np.asarray(curve.evaluate(ends))
        boxes = [curve.bounds(*pair) for pair in zip(ends, ends[1:])]
        balls = [float(np.linalg.norm(np.maximum(high - one, one - low))) for (low, high), one in zip(boxes, points)]
        margins, _ = _quadric_side_margin.margins(_quadric_side_margin.forms(curve), points, np.asarray(balls))
        if not balls_known:     # each piece as a part of one proved arc
            assert np.all(np.isfinite(margins))
            margins, _ = _quadric_side_margin.margins(_quadric_side_margin.forms(curve), points)
        shares = []
        for index in np.flatnonzero(np.isfinite(margins)):
            run = points[index + 1] - points[index]
            inner = np.asarray(curve.evaluate(np.linspace(ends[index], ends[index + 1], 33)))
            place = np.clip((inner - points[index]) @ run / (run @ run), 0.0, 1.0)
            shares.append(np.linalg.norm(inner - points[index] - place[:, None] * run, axis=1).max() / margins[index])
        return len(shares), max(shares)

    pipe = Cylinder((0, 0, 0), (1, 0, 0), (0, 1, 0), 1.0, 4.0, 0.0, 2.0)
    ring = QuadricIntersectionCurve(pipe, Plane((1, 0, 0), (0, 1, 0), (0, 0, 1)), 0.0, 1.5)
    proved, share = largest_share(ring, 64)
    assert proved == 64 and 0.7 < share < 1.0       # a circle: with half the margin this fails
    proved, share = largest_share(ring, 64, balls_known=False)
    assert proved == 64 and 0.7 < share < 1.0
    curves = {type(edge.curve): edge.curve for edge in pipe_joint(1.0, 0.4, 45).edges.values()
              if type(edge.curve) in contacts._intersection_curves()}
    assert curves
    for curve in curves.values():
        proved, share = largest_share(curve, 512)
        assert proved == 512 and share < 1.0
        # A lopsided change of coordinates is left to the boxes, a turned and moved curve is not.
        turned = [(0.0, -1.0, 0.0, 3.0), (1.0, 0.0, 0.0, -2.0), (0.0, 0.0, 1.0, 5.0), (0.0, 0.0, 0.0, 1.0)]
        assert largest_share(curve.transformed(turned), 512) == (512, pytest.approx(share, rel=1e-3))
        flat = [(1.0, 0.0, 0.0, 0.0), (0.0, 1.0, 0.0, 0.0), (0.0, 0.0, 0.01, 0.0), (0.0, 0.0, 0.0, 1.0)]
        assert _quadric_side_margin.forms(curve.transformed(flat)) is None


def test_steep_members_at_a_weld_line_are_proved(joint, proved):
    model, face, along = joint
    foot, way, inward, normal = along(0.4)
    for points, kind in (([foot, foot + normal + 0.3 * inward], "touch_point"),
                         ([foot + 0.1 * inward - 0.5 * normal, foot + 0.1 * inward + 0.7 * normal], "cross"),
                         ([foot - 0.1 * inward - 0.5 * normal, foot - 0.1 * inward + 0.7 * normal], "disjoint")):
        result = ask_joint(joint, line_or_arc(model, points, False))
        assert result.kind.value == kind and not is_sampled(result)
