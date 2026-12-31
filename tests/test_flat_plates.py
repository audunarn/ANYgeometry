"""Distances from flat plates, and where a line first comes onto one (``anygeometry.flat_plates``)."""
from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.flat_plates import flat_plate, support_distance
from anygeometry.nurbs import NurbsCurve
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, Plane


def frame(seed):
    if not seed:
        return np.eye(3), np.zeros(3)
    random = np.random.default_rng(seed)
    return np.linalg.qr(random.normal(size=(3, 3)))[0], random.uniform(-20, 20, 3)


def plate(rings, *, seed=0, reverse=()):
    """A flat face without a stored plane; a ring has (x, y) corners, and (via, corner) where an arc comes to a corner."""
    model, (axes, shift) = GeometryModel(), frame(seed)

    def place(x, y, z=0.0):
        return axes @ (x, y, z) + shift

    loops = []
    for ring in rings:
        corners = [item[1] if isinstance(item[0], tuple) else item for item in ring]
        points = [model.add_point(*place(*corner)) for corner in corners]
        loop = []
        for k, item in enumerate(ring):
            a, b, turned = points[k - 1], points[k], len(loop) in reverse
            a, b = (b, a) if turned else (a, b)
            loop.append(OrientedEdge(model.add_arc(a, model.add_point(*place(*item[0])), b) if isinstance(item[0], tuple)
                                     else model.add_line(a, b), not turned))
        loops.append(tuple(loop))
    face = model.add_face([use.edge for use in loops[0]])
    if loops[1:]:
        model._put_entity("face", replace(model.faces[face], holes=tuple(loops[1:])))
    return model, face, place


SQUARE = [(0, 0), (10, 0), (10, 10), (0, 10)]
NOTCH = [(0, 0), (10, 0), (10, 10), (7, 10), (7, 6), (3, 6), (3, 10), (0, 10)]
HATCH = [((5, 5.4), (5.4, 5)), ((5, 4.6), (4.6, 5))]
H = math.sqrt(.5)
ROUND = [(0, 0), (4, 0), (4, 3), ((3 + H, 3 + H), (3, 4)), (0, 4)]


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("reverse", [(), (0, 2)])
@pytest.mark.parametrize("rings, point, distance", [
    ([SQUARE], (3, 4, 0), 0), ([SQUARE], (3, 4, 4e-4), 4e-4), ([SQUARE], (10 + 3e-4, 5, 4e-4), 5e-4), ([SQUARE], (13, 14, 12), 13),
    ([NOTCH], (7 - 4e-4, 8, 0), 4e-4), ([NOTCH], (5, 8, 0), 2), ([NOTCH], (7, 8, 0), 0), ([NOTCH], (8, 6, 0), 0),
    ([[(0, 0), (4, 0), (1, 2)]], (1.25, .5, 0), 0), ([[(0, 0), (4, 0), (1, 2)]], (3, 1.8, 0), 3.4 / math.sqrt(13)),
    ([SQUARE, HATCH], (5, 5, 0), .4), ([SQUARE, HATCH], (5, 5, .3), .5),
    ([SQUARE, HATCH], (5 + (.4 - 4e-4) * math.cos(.05), 5 + (.4 - 4e-4) * math.sin(.05), 0), 4e-4),
    ([SQUARE, HATCH], (5 + (.4 + 4e-4) * math.cos(.05), 5 + (.4 + 4e-4) * math.sin(.05), 0), 0),
    ([ROUND], (3 + (1 - 4e-4) * math.cos(.7), 3 + (1 - 4e-4) * math.sin(.7), 0), 0), ([ROUND], (3 + math.cos(.7), 3 + math.sin(.7), 0), 0),
    ([ROUND], (3 + (1 + 4e-4) * math.cos(.7), 3 + (1 + 4e-4) * math.sin(.7), 0), 4e-4), ([ROUND], (4, 4, 0), math.sqrt(2) - 1)])
def test_the_distance(rings, point, distance, seed, reverse):
    model, face, place = plate(rings, seed=seed, reverse=reverse)
    found = flat_plate(model, face)
    nearest, distances = found.nearest([place(*point)])
    assert distances[0] == pytest.approx(distance, abs=1e-12) and math.dist(nearest[0], place(*point)) == pytest.approx(distance, abs=1e-12)
    assert found.nearest(nearest)[1][0] < 1e-12


def test_it_agrees_with_the_projection_where_that_has_parameters():
    model, points = GeometryModel(), np.random.default_rng(3).uniform((-1, -1, -1), (6, 5, 1), (400, 3))
    face = model.add_plate(model.add_points([(0, 0, 0), (5, 0, 0), (5, 4, 0), (0, 4, 0)]))
    nearest, _uv, distances = model.project_to_face_many(face, points)
    ours = flat_plate(model, face).nearest(points)
    assert np.allclose(ours[1], distances, atol=1e-12) and np.allclose(ours[0], nearest, atol=1e-12)


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("rings, start, end, length", [
    ([SQUARE], (3, 4, 4e-4), (3, 4, 2), None), ([SQUARE], (3, 4, 4e-4), (3, 4, -2), 4e-4), ([SQUARE], (3, 4, 0), (3, 4, -2), 0),
    ([SQUARE], (-1, 5, 0), (20, 5, 0), 1), ([SQUARE], (-1, 5, 1e-6), (20, 5, 1e-6), None), ([SQUARE], (-1, 9, 0), (2, 12, 0), math.sqrt(2)),
    ([SQUARE], (-1, 9.1, 0), (2, 12.1, 0), None), ([SQUARE], (-3, 5, 0), (-1, 5, 0), None),
    ([NOTCH], (5, 9, 0), (5, 1, 0), 3), ([NOTCH], (5, 9, .3), (5, 1, -.1), 6 * math.hypot(8, .4) / 8),
    ([SQUARE, HATCH], (5, 5, 0), (5, 9, 0), .4), ([SQUARE, HATCH], (5, 5, 1), (5, 5, -1), None),
    ([SQUARE, HATCH], (5, 5.4, 1), (5, 5.4, -1), 1), ([ROUND], (4, 4, 0), (3, 3, 0), math.sqrt(2) - 1),
    ([ROUND], (3 + 2 * H, 3, 0), (3, 3 + 2 * H, 0), 1)])
def test_the_first_contact(rings, start, end, length, seed):
    model, face, place = plate(rings, seed=seed)
    found = flat_plate(model, face).first_contact(place(*start), place(*end))
    assert found is None if length is None else found == pytest.approx(length, abs=1e-9)


def spline_corner(seed):
    """A 4 m square whose corner at (4, 4) is cut by the parabola from (4, 3) to (3, 4), and a round opening of two ellipses."""
    model, (axes, shift) = GeometryModel(), frame(seed)

    def place(x, y, z=0.0):
        return axes @ (x, y, z) + shift

    a, b, c, d, e = (model.add_point(*place(*corner)) for corner in ((0, 0), (4, 0), (4, 3), (3, 4), (0, 4)))
    bow = NurbsCurve(2, (0, 0, 0, 1, 1, 1), tuple(tuple(place(*point)) for point in ((4, 3), (4, 4), (3, 4))))
    face = model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_curve(c, d, bow), model.add_line(d, e), model.add_line(e, a)])
    left, right = model.add_point(*place(.5, 1)), model.add_point(*place(1.5, 1))
    halves = [EllipticArc(tuple(place(1, 1)), tuple(axes @ (.5, 0, 0)), tuple(axes @ (0, .3, 0)), turn, math.pi) for turn in (0.0, math.pi)]
    hole = (OrientedEdge(model.add_curve(right, left, halves[0]), True), OrientedEdge(model.add_curve(left, right, halves[1]), True))
    model._put_entity("face", replace(model.faces[face], holes=(hole,)))
    return model, face, place


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_other_curves_are_measured_as_they_are(seed):
    model, face, place = spline_corner(seed)
    plate = flat_plate(model, face)
    for t in np.linspace(.003, .997, 41):
        foot, way = np.array((4 - t * t, 3 + 2 * t - t * t)), np.array((1 - t, t)) / math.hypot(t, 1 - t)
        turn = 2 * math.pi * t
        rim, into = np.array((1 + .5 * math.cos(turn), 1 + .3 * math.sin(turn))), -np.array((.3 * math.cos(turn), .5 * math.sin(turn)))
        into /= np.linalg.norm(into)
        for point, off in ((foot, way), (rim, into)):
            for gap in (0.0, 1e-8, 1e-6, 4e-4, 1e-2):
                inside, outside = plate.nearest([place(*(point - gap * off)), place(*(point + gap * off))])[1]
                assert inside < 1e-9 and outside == pytest.approx(gap, abs=1e-9)
    with pytest.raises(GeometryError, match="straight sides"):
        plate.first_contact(place(0, 0, 1), place(0, 0, -1))
    assert not plate.exact


def polygon_distance(ring, point):
    """The distance from the region in a closed polyline, by itself."""
    a, b = ring, np.roll(ring, -1, axis=0)
    way = b - a
    keep = (way ** 2).sum(axis=1) > 0
    a, b, way = a[keep], b[keep], way[keep]
    along = np.clip(((point - a) * way).sum(axis=1) / (way ** 2).sum(axis=1), 0, 1)
    away = np.linalg.norm(a + along[:, None] * way - point, axis=1).min()
    crosses = (a[:, 1] > point[1]) != (b[:, 1] > point[1])
    at = a[crosses, 0] + (point[1] - a[crosses, 1]) * way[crosses, 0] / way[crosses, 1]
    return 0.0 if (point[0] < at).sum() % 2 else away


def notched():
    """A 4 m square with a relief notch 40 mm wide in its top side, all in one spline; the notch is 1e-5 of its parameters."""
    x, low, high = 2.0, .50045, .50046
    knots = (0, 0, 0, low, low, high, high, 1, 1, 1)
    controls = ((4, 4, 0), (3, 4, 0), (x + .02, 4, 0), (x, 3.9, 0), (x - .02, 4, 0), (1, 4, 0), (0, 4, 0))
    return NurbsCurve(2, knots, controls)


@pytest.mark.parametrize("shape", ["corner", "notch", "wave"])
def test_places_all_around_a_spline_side(shape):
    """Against a polygon of many points: near the curve, near its ends and corners, and further off."""
    random, model = np.random.default_rng(5), GeometryModel()
    curve, (start, end), rest = {
        "corner": (NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((4, 3, 0), (4, 4, 0), (3, 4, 0))), ((4, 3), (3, 4)), [(0, 4), (0, 0), (4, 0)]),
        "notch": (notched(), ((4, 4), (0, 4)), [(0, 0), (4, 0)]),
        "wave": (NurbsCurve(3, (0, 0, 0, 0, .3, .3, .3, 1, 1, 1, 1), ((4, 4, 0), (3.5, 5, 0), (3, 3, 0), (2.5, 4, 0), (2, 3, 0), (1, 6, 0), (0, 4, 0))),
                 ((4, 4), (0, 4)), [(0, 0), (4, 0)])}[shape]
    a, b = model.add_point(*start, 0), model.add_point(*end, 0)
    corners = [b, *(model.add_point(*corner, 0) for corner in rest), a]
    face = model.add_face([model.add_curve(a, b, curve), *(model.add_line(c, d) for c, d in zip(corners, corners[1:]))])
    breaks = [0.0, *curve.breakpoints(), 1.0]
    fine = np.concatenate([np.linspace(low, high, 20001) for low, high in zip(breaks, breaks[1:])])
    ring = np.concatenate([np.asarray(curve.evaluate(fine))[:, :2], np.array(rest, dtype=float)])
    near = ring[random.integers(0, len(fine), 150)] + random.normal(size=(150, 2)) * 10.0 ** random.uniform(-6, -1, (150, 1))
    at_ends = np.array([start, end])[random.integers(0, 2, 60)] + random.normal(size=(60, 2)) * 10.0 ** random.uniform(-6, -1, (60, 1))
    places = np.concatenate([near, at_ends, random.uniform(-1, 5, (60, 2)), [(4.000005, 2.996), (2, 3.9504), (2, 3.9496)]])
    found = flat_plate(model, face).nearest(np.column_stack([places, np.zeros(len(places))]))[1]
    assert np.allclose(found, [polygon_distance(ring, place) for place in places], atol=2e-8, rtol=0)


def test_the_distance_from_a_surface_without_end():
    random = np.random.default_rng(1)
    points = random.uniform(-3, 3, (50, 3))
    axis = np.array((1.0, 2.0, 2.0)) / 3
    along = points @ axis
    off = np.linalg.norm(points - along[:, None] * axis, axis=1)
    model, across = GeometryModel(), np.array((2.0, -2.0, 1.0)) / 3

    def measured(surface, radii=(1, 1), curve=None):
        """On a panel of a quarter turn between the heights 0.5 and 2.5."""
        other, ring = np.cross(axis, across), []
        for height, radius, turns in ((.5, radii[0], (0, 45, 90)), (2.5, radii[1], (90, 45, 0))):
            ring.append([model.add_point(*(height * axis + radius * (math.cos(math.radians(t)) * across + math.sin(math.radians(t)) * other)))
                         for t in turns])
        (a, b, c), (d, e, f) = ring
        side = model.add_line(c, d) if curve is None else model.add_curve(c, d, curve(model.vertex_position(c), model.vertex_position(d)))
        return support_distance(model, model.add_face([model.add_arc(a, b, c), side, model.add_arc(d, e, f), model.add_line(f, a)],
                                                      surface=surface), points)

    flat = model.add_plate(model.add_points([(0, 0, 1), (2, 0, 1), (2, 3, 1), (0, 3, 1)]))
    assert np.allclose(support_distance(model, flat, points), abs(points[:, 2] - 1))
    beyond = np.maximum(np.maximum(.5 - along, along - 2.5), 0)
    cylinder = Cylinder((0, 0, 0), axis, (2, -2, 1), 1.5, 4.0)
    assert np.allclose(measured(cylinder, (1.5, 1.5)), np.hypot(off - 1.5, beyond))
    assert np.allclose(measured(Cone((0, 0, 0), axis, (2, -2, 1), 1.0, 4.0, 4.0), (1.375, 2.875)),
                       np.maximum(abs(off - 1 - .75 * along) * .8, beyond))
    line = lambda a, b: NurbsCurve(1, (0, 0, 1, 1), (tuple(a), tuple(b)))
    assert np.allclose(measured(cylinder, (1.5, 1.5), line), abs(off - 1.5))     # a side of another kind says nothing of the heights
    bare = model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (4, 0, 0), (4, 4, 1), (0, 4, 0)]), close=True))
    assert support_distance(model, bare, points) is None


def test_no_place_of_a_panel_is_nearer_than_the_quick_distance():
    """A panel with slanted ends on a turned cylinder; the quick distance is never more than the measured one."""
    axes, shift = frame(4)
    model, random = GeometryModel(), np.random.default_rng(4)

    def place(turn, height, radius=5.0):
        return axes @ (radius * math.cos(turn), radius * math.sin(turn), height) + shift

    a, b, c, d = (model.add_point(*place(*corner)) for corner in ((0, 0), (1, 0), (1, 3), (0, 3)))
    face = model.add_face([model.add_arc(a, model.add_point(*place(.5, 0)), b), model.add_line(b, c),
                           model.add_arc(c, model.add_point(*place(.5, 3)), d), model.add_line(d, a)],
                          surface=Cylinder(shift, axes[:, 2], axes[:, 0], 5.0, 3.0, 0.0, 1.0))
    points = [place(*item) for item in random.uniform((-.2, -1, 4), (1.2, 4, 6), (60, 3))]
    quick, exact = support_distance(model, face, points), model.project_to_face_many(face, points)[2]
    assert (quick <= exact + 1e-9).all() and (quick > .9 * exact).sum() > 20


def test_an_edit_of_the_model_does_not_change_a_plate():
    """The corner of a 4 m square rounded by a spline, whose control point is moved."""
    model = GeometryModel()
    a, b, c, d, e, control = (model.add_point(x, y, 0) for x, y in ((0, 0), (4, 0), (4, 3), (3, 4), (0, 4), (4, 4)))
    face = model.add_face([model.add_line(a, b), model.add_line(b, c), model.add_spline(c, (control,), d), model.add_line(d, e), model.add_line(e, a)])
    points = [(3.65, 3.65, 0), (3.9, 3.9, 0)]
    kept, inside = flat_plate(model, face), flat_plate(model, face).nearest(points)[1]
    model.move_point(control, 3, 3, 0)
    assert np.array_equal(kept.nearest(points)[1], inside)
    assert flat_plate(model, face).nearest(points)[1] == pytest.approx([.4 * math.sqrt(2), .894427], abs=1e-6)


def test_a_line_that_touches_an_arc_does_so_once():
    """A quarter disc and the line that touches its arc 5 m along at (3, 4), and lines a little to either side."""
    model, face, _place = plate([[(0, 0), (5, 0), ((3, 4), (0, 5))]])
    for turn in range(5):
        off = np.array((.6, .8, 0)) * (0, 1e-6, -1e-6, 1e-3, -1e-3)[turn]
        found = flat_plate(model, face).first_contact(off + (7, 1, 0), off + (-1, 7, 0))
        expected = 5 if not turn else None if turn % 2 else 5 - math.sqrt(25 - (5 - np.linalg.norm(off)) ** 2)
        assert found is None if expected is None else found == pytest.approx(expected, abs=1e-9)


def test_a_surface_of_its_own_is_not_taken_for_flat():
    """A level rim on a surface that dips 0.25 m inside it, z = (|x - 2| + |y - 2| - 1) / 4; without the surface it is flat."""
    model, way = GeometryModel(), np.linspace(0, 4, 5)

    def height(x, y):
        return np.column_stack([x, y, (abs(x - 2) + abs(y - 2) - 1) / 4])

    support = CoonsSurface(height(way, 0 * way), height(0 * way + 4, way), height(way, 0 * way + 4), height(0 * way, way))
    rim = model.add_polyline(model.add_points([(2, 1, 0), (3, 2, 0), (2, 3, 0), (1, 2, 0)]), close=True)
    face = model.add_face(rim, surface=support)
    assert flat_plate(model, face) is None
    model._put_entity("face", replace(model.faces[face], surface=None))
    assert flat_plate(model, face) is not None


def test_what_is_not_flat_or_has_other_sides_is_none():
    model = GeometryModel()
    warped = model.add_face(model.add_polyline(model.add_points([(0, 0, 0), (4, 0, 0), (4, 4, .01), (0, 4, 0)]), close=True))
    assert flat_plate(model, warped) is None


def test_the_points_must_be_finite():
    model, face, _place = plate([SQUARE])
    with pytest.raises(GeometryError, match="finite"):
        flat_plate(model, face).nearest([(math.nan, 0, 0)])


def test_the_model_is_not_changed():
    model, face, _place = plate([SQUARE, HATCH])
    before = model.revision
    flat_plate(model, face).nearest(np.zeros((3, 3)))
    assert model.revision == before
