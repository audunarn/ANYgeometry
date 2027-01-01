"""Distances from plates, and where a line first comes onto a flat one (``anygeometry.flat_plates``)."""
from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.flat_plates import CurvedPlate, flat_plate
from anygeometry.line_ranges import LineRange
from anygeometry.nurbs import NurbsCurve, NurbsSurface
from anygeometry.surfaces import Cone, CoonsSurface, Cylinder, ExtrudedSurface, RuledSurface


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
        plate.first_contact(place(1.5, 1, 1), place(1.5, 1, -1))
    # A line that is not near the curves is decided: above the plate, through it elsewhere, along a straight side.
    assert not plate.decides(place(1.5, 1, 1), place(1.5, 1, -1)) and plate.decides(place(1.5, 1, 4e-4), place(1.5, 1, 1))
    assert plate.first_contact(place(1.5, 1, 4e-4), place(1.5, 1, 1)) is None
    assert plate.first_contact(place(2.2, 1, 1), place(2.2, 1, -1)) == pytest.approx(1, abs=1e-12)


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


def turned(seed):
    axes, shift = frame(seed)
    return axes * np.sign(np.linalg.det(axes)), shift


def curved(kind, seed, steps):
    """A plate on a cylinder or a cone from rings and rulings: its angles and heights are ``steps``; also with a turned frame."""
    axes, shift = turned(seed)
    surface = (Cylinder(shift, axes[:, 2], axes[:, 0], 1.5, 4.0) if kind == "cylinder"
               else Cone(shift, axes[:, 2], axes[:, 0], 1.0, 4.0, 4.0))
    radius = (lambda height: 1.5) if kind == "cylinder" else (lambda height: 1 + .75 * height)
    model = GeometryModel()

    def place(turn, height, out=0.0):
        return shift + axes @ ((radius(height) + out) * math.cos(turn), (radius(height) + out) * math.sin(turn), height)

    corners, sides = [model.add_point(*place(*step)) for step in steps], []
    for k, (turn, height) in enumerate(steps):
        after = steps[(k + 1) % len(steps)]
        via = None if after[0] == turn else model.add_point(*place((turn + after[0]) / 2, height))
        ends = corners[k], corners[(k + 1) % len(steps)]
        sides.append(model.add_line(*ends) if via is None else model.add_arc(ends[0], via, ends[1]))
    return model, model.add_face(sides, surface=surface), place


PLAIN = [(0, .5), (1.6, .5), (1.6, 2.5), (0, 2.5)]
STEPPED = [(0, .5), (1, .5), (1, 1.2), (.5, 1.2), (.5, 2.5), (0, 2.5)]


@pytest.mark.parametrize("seed", [0, 4])
@pytest.mark.parametrize("kind", ["cylinder", "cone"])
@pytest.mark.parametrize("steps", [PLAIN, PLAIN[::-1], STEPPED, STEPPED[::-1]])
def test_a_curved_plate_is_as_far_as_its_points_are(kind, seed, steps):
    """Against many points of the plate, close to it, across from it and near its axis; ``at_least`` is never more."""
    model, face, place = curved(kind, seed, steps)
    random, ours = np.random.default_rng(4), CurvedPlate(model, face)
    grid = [(t, h) for t in np.linspace(0, 1.6 if len(steps) == 4 else 1, 201) for h in np.linspace(.5, 2.5, 201)
            if len(steps) == 4 or t <= .5 or h <= 1.2]
    cloud = np.array([place(*item) for item in grid])
    items = np.concatenate([random.uniform((-1, 0, -.4), (2.2, 3, .5), (40, 3)), random.uniform((-3, -1, -1.4), (3, 4, 1), (40, 3))])
    points = np.array([place(*item) for item in items])
    nearest, distances = ours.nearest(points)
    expected = np.array([np.linalg.norm(cloud - point, axis=1).min() for point in points])
    assert (distances <= expected + 1e-9).all() and (expected ** 2 - distances ** 2 <= .03 ** 2 + .1 * distances).all()
    assert np.allclose(np.linalg.norm(nearest - points, axis=1), distances)
    assert np.allclose(model.project_to_face_many(face, nearest)[2], 0, atol=2e-7)          # it is a place of the plate
    assert (ours.at_least(points) <= distances + 1e-9).all()


@pytest.mark.parametrize("kind", ["cylinder", "cone"])
def test_only_what_a_side_or_a_whole_range_does_not_decide_is_projected(kind, monkeypatch):
    model, face, place = curved(kind, 4, PLAIN)
    other, stepped, _place = curved(kind, 4, STEPPED)
    monkeypatch.setattr(GeometryModel, "project_to_face_many", None)
    gap = 4e-4
    assert CurvedPlate(model, face).nearest([place(.5, 1, gap), place(1.6 + gap, 1), place(-gap, 1)])[1] == pytest.approx(
        [gap * (1 if kind == "cylinder" else .8), *[2 * math.sin(gap / 2) * (1.5 if kind == "cylinder" else 1.75)] * 2], abs=1e-9)
    assert CurvedPlate(other, stepped).nearest([place(1 + gap, 1)])[1][0] > 3e-4
    assert CurvedPlate(other, stepped).nearest([place(.8, 2)])[1] == pytest.approx(                    # beside the step
        [2 * math.sin(.15) * (1.5 if kind == "cylinder" else 2.5)], rel=.02)


def test_a_curved_plate_with_an_opening():
    model, face, place = curved("cylinder", 0, PLAIN)
    corners = [model.add_point(*place(*corner)) for corner in ((.5, 1), (.5, 2), (1, 2), (1, 1))]
    ring = [model.add_line(corners[0], corners[1]), model.add_arc(corners[1], model.add_point(*place(.75, 2)), corners[2]),
            model.add_line(corners[2], corners[3]), model.add_arc(corners[3], model.add_point(*place(.75, 1)), corners[0])]
    model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(edge, True) for edge in ring),)))
    assert CurvedPlate(model, face).nearest([place(.75, 1.5)])[1] == pytest.approx(3 * math.sin(.125), abs=1e-9)


def test_the_rim_of_a_slanted_extruded_wall_is_measured_in_space():
    """The projection looks along the wall, and says 1.3 mm."""
    model = GeometryModel()
    place = lambda t, up: model.add_point(5 * math.cos(t) + 6 * up, 5 * math.sin(t), 3 * up)
    a, b, c, d = place(0, 0), place(1, 0), place(1, 1), place(0, 1)
    face = model.add_face([model.add_arc(a, place(.5, 0), b), model.add_line(b, c), model.add_arc(c, place(.5, 1), d), model.add_line(d, a)],
                          surface=ExtrudedSurface(EllipseDirectrix((0, 0, 0), (5, 0, 0), (0, 5, 0), 0.0, 1.0), (6, 0, 3)))
    nearest, distances = CurvedPlate(model, face).nearest([(11.0005, 0, 2.9996), (8, 0, 1.5)])
    assert distances == pytest.approx([math.hypot(5e-4, 4e-4), 0], abs=1e-9) and nearest[0] == pytest.approx((11, 0, 3))


def wall(vector, other=5.0, first=-.5, sweep=1.0, step=False, ranges=((0.0, 1.0), (0.0, 1.0))):
    """An extruded wall on an ellipse with the half axes 5 and ``other``; with a ``step``, half of it is only half as high."""
    model, way = GeometryModel(), np.array(vector, dtype=float)
    place = lambda t, up: np.array((5 * math.cos(first + t * sweep), other * math.sin(first + t * sweep), 0)) + up * way
    corners = [(0, 0), (1, 0), *([(1, .5), (.5, .5), (.5, 1)] if step else [(1, 1)]), (0, 1)]
    points, sides = [model.add_point(*place(*corner)) for corner in corners], []
    for k, (t, up) in enumerate(corners):
        after = corners[(k + 1) % len(corners)]
        ends = points[k], points[(k + 1) % len(corners)]
        sides.append(model.add_line(*ends) if after[0] == t else model.add_curve(*ends, EllipticArc(
            tuple(up * way), (5.0, 0.0, 0.0), (0.0, float(other), 0.0), first + t * sweep, (after[0] - t) * sweep)))
    face = model.add_face(sides, surface=ExtrudedSurface(EllipseDirectrix((0, 0, 0), (5, 0, 0), (0, other, 0), first, sweep), vector, *ranges))
    return model, face, place


@pytest.mark.parametrize("vector, other, first, sweep, step, ranges", [
    ((6, 0, 3), 5, -.5, 1, False, ((0, 1), (0, 1))), ((1, 2, 3), 5, -.5, 1, False, ((1, 0), (1, 0))), ((0, 0, 3), 5, -.5, 1, False, ((0, 1), (0, 1))),
    ((0, 9, 3), 5, -.5, 1, False, ((0, 1), (0, 1))), ((0, 0, 3), 2, 0, math.pi / 2, False, ((0, 1), (0, 1))), ((1, 1, 3), 2, 0, math.pi / 2, False, ((-.2, 1.1), (-.5, 2))),
    ((1, 1, 3), 2, 0, 1.5, True, ((0, 1), (0, 1))), ((0, 0, 3), 1, .3, 2.6, False, ((0, 1), (0, 1)))])
def test_an_extruded_wall_is_measured_square_to_it(vector, other, first, sweep, step, ranges):
    """Against many of its points: round and oval, upright and slanted, whole and with a step, near its corners and further off."""
    model, face, place = wall(vector, other, first, sweep, step, ranges)
    random, points, way = np.random.default_rng(7), [], np.array(vector, dtype=float)
    for t, up, off in random.uniform((-.1, -.1, -1), (1.1, 1.1, 1), (30, 3)):
        turn = first + t * sweep
        normal = np.cross((-5 * math.sin(turn), other * math.cos(turn), 0), way)
        points.append(place(t, up) + normal / np.linalg.norm(normal) * off * (1e-3 if len(points) % 2 else .3))
    shares = np.linspace(0, 1, 401)
    cloud = np.array([place(t, up) for t in shares for up in shares if not step or t <= .5 or up <= .5])
    ours = CurvedPlate(model, face)
    nearest, distances = ours.nearest(points)
    expected = np.array([np.linalg.norm(cloud - point, axis=1).min() for point in points])
    assert (distances <= expected + 1e-9).all() and (expected ** 2 - distances ** 2 <= .03 ** 2 + .05 * distances).all()
    assert np.allclose(np.linalg.norm(nearest - points, axis=1), distances)
    assert np.allclose(model.project_to_face_many(face, nearest)[2], 0, atol=1e-6)           # it is a place of the wall
    assert (ours.at_least(points) <= distances + 1e-9).all()


@pytest.mark.parametrize("vector, other, first, sweep, point, distance", [
    ((6, 0, 3), 5, -.5, 1, (10.99873167, 0, 3.00003666), 6e-4), ((0, 9, 3), 5, -.5, 1, (4.38898262, 6.60246724, 3.00006463), 7e-4),
    ((0, 0, 3), 2, 0, math.pi / 2, (5 * math.cos(1.1) + 7.5e-4 * 2 * math.cos(1.1) / math.hypot(5 * math.sin(1.1), 2 * math.cos(1.1)),
                                    2 * math.sin(1.1) + 7.5e-4 * 5 * math.sin(1.1) / math.hypot(5 * math.sin(1.1), 2 * math.cos(1.1)), 1.5), 7.5e-4)])
def test_small_gaps_to_slanted_and_oval_walls(vector, other, first, sweep, point, distance, monkeypatch):
    model, face, _place = wall(vector, other, first, sweep)
    monkeypatch.setattr(GeometryModel, "project_to_face_many", None)
    assert CurvedPlate(model, face).nearest([point])[1] == pytest.approx(distance, abs=2e-8)


def opening(model, face, place, middle, size, count=32):
    """Cuts a round opening from splines out of a face: ``place`` gives points for two coordinates of the surface."""
    round_ = lambda t: np.array(place(middle[0] + size[0] * math.cos(t), middle[1] + size[1] * math.sin(t)))
    slope = lambda t: (round_(t + 1e-5) - round_(t - 1e-5)) / 2e-5 * (math.tau / count) / 3
    turns = [k * math.tau / count for k in range(count)]
    ring = [model.add_point(*round_(t)) for t in turns]
    edges = [model.add_spline(ring[k], [model.add_point(*(round_(t) + slope(t))), model.add_point(*(round_(t + math.tau / count) - slope(t + math.tau / count)))],
                              ring[(k + 1) % count]) for k, t in enumerate(turns)]
    model._put_entity("face", replace(model.faces[face], holes=(*model.faces[face].holes, tuple(OrientedEdge(edge, True) for edge in edges))))


def tank(kind, first=0.0, sweep=math.tau):
    """A wall 10 high, or one that goes round, with two rims; ``add_face`` makes none like that, the distances take it."""
    model, half = GeometryModel(), {"oval": 2.0}.get(kind, 5.0)
    radius = lambda up: 5 + .1 * up if kind == "cone" else 5.0
    place = lambda t, up: (radius(up) * math.cos(t), radius(up) * half / 5 * math.sin(t), up)
    turns = [first + sweep * k / 4 for k in range(5)]
    low, high = ([model.add_point(*place(t, up)) for t in (turns[:4] if sweep == math.tau else turns)] for up in (0, 10))
    ring = lambda points, up: [model.add_curve(points[k], points[(k + 1) % len(points)], EllipticArc(
        (0.0, 0.0, float(up)), (radius(up), 0.0, 0.0), (0.0, radius(up) * half / 5, 0.0), turns[k], sweep / 4)) for k in range(4)]
    under, over = [OrientedEdge(e, True) for e in ring(low, 0)], [OrientedEdge(e, False) for e in ring(high, 10)[::-1]]
    start = (math.cos(low_turn := min(first, first + sweep) - .2), math.sin(low_turn), 0) if sweep != math.tau else (1, 0, 0)
    surface = {"cylinder": lambda: Cylinder((0, 0, 0), (0, 0, 1), start, 5.0, 10.0), "cone": lambda: Cone((0, 0, 0), (0, 0, 1), start, 5.0, 6.0, 10.0),
               "oval": lambda: ExtrudedSurface(EllipseDirectrix((0, 0, 0), (5, 0, 0), (0, 2, 0), first, sweep), (0, 0, 10))}[kind]()
    if sweep != math.tau:
        ends = OrientedEdge(model.add_line(low[-1], high[-1]), True), OrientedEdge(model.add_line(low[0], high[0]), False)
        return model, model.add_face_from_loop([*under, ends[0], *over, ends[1]], surface=surface), place
    away = model.add_points([(50, 0, 0), (51, 0, 0), (51, 1, 0), (50, 1, 0)])
    face = model.add_face([model.add_line(a, b) for a, b in zip(away, away[1:] + away[:1])])                     # to be put in its place
    model._put_entity("face", replace(model.faces[face], loop=tuple(under), holes=(tuple(over),), corners=(), surface=surface))
    return model, face, place


@pytest.mark.parametrize("kind", ["cylinder", "cone", "oval"])
@pytest.mark.parametrize("first, sweep, middle", [(0, math.tau, 2.0), (0, math.tau, 0.5), (3.0, math.tau, 6.0), (-2.2, 4.4, 1.0), (2.2, -4.4, 1.0)])
def test_a_wall_with_a_round_opening(kind, first, sweep, middle, monkeypatch):
    """The outline is laid out flat, also where the wall goes round; nothing is projected, which would cut the opening into chords.
    The splines leave the wall by up to 2e-6."""
    model, face, place = tank(kind, first, sweep)
    opening(model, face, place, (middle, 5), (.3, 1.5))
    opening(model, face, place, (middle + .7, 5), (.2, 1))
    monkeypatch.setattr(GeometryModel, "project_to_face_many", None)
    ours = CurvedPlate(model, face)
    around = lambda t, size: place(middle + size * .3 * math.cos(t), 5 + size * 1.5 * math.sin(t))
    rim = np.array([around(t, 1) for t in np.linspace(0, math.tau, 40001)])
    for t in np.linspace(.05, 6.2, 40):
        inside, outside = around(t, 1 - 5e-4), around(t, 1 + 5e-4)
        distances = ours.nearest([inside, outside])[1]
        assert distances == pytest.approx([np.linalg.norm(rim - inside, axis=1).min(), 0], abs=2e-5) and distances[0] > 1e-4
    random = np.random.default_rng(3)
    turns, heights = first + sweep * random.uniform(0, 1, 40), random.uniform(0, 10, 40)
    points = np.array([place(*item) for item in zip(turns, heights)]) * np.column_stack([1 + random.uniform(-1.2, .2, 40)] * 2 + [np.ones(40)])
    t, up = (grid.ravel() for grid in np.meshgrid(first + sweep * np.linspace(0, 1, 1201), np.linspace(0, 10, 201)))
    on = np.ones(len(t), dtype=bool)
    for shift, size in ((middle, (.3, 1.5)), (middle + .7, (.2, 1))):
        for turn in (-math.tau, 0, math.tau):
            on &= ((t + turn - shift) / size[0]) ** 2 + ((up - 5) / size[1]) ** 2 >= 1
    out = 5 + .1 * up[on] if kind == "cone" else 5.0
    cloud = np.column_stack([out * np.cos(t[on]), out * (.4 if kind == "oval" else 1) * np.sin(t[on]), up[on]])
    expected = np.array([np.linalg.norm(cloud - point, axis=1).min() for point in points])
    found = ours.nearest(points)[1]
    assert (found <= expected + 1e-4).all() and (found >= expected - .06).all()


@pytest.mark.parametrize("kind, first, sweep, middle", [("cylinder", 1.0, 3.0, 2.4), ("cylinder", 4.0, -3.0, 2.0), ("oval", -2.2, 4.4, .3), ("oval", 3.0, -2.6, 1.7)])
def test_a_wall_with_an_opening_from_two_slanted_cuts(kind, first, sweep, middle, monkeypatch):
    """A valid model: the sides of the opening are ellipses that lie on the wall."""
    model, face, place = tank(kind, first, sweep)
    half, high, deep = .4, 1.2, 5.0 if kind == "cylinder" else 2.0
    rise = high / (1 - math.cos(half))
    edge = lambda t, side: 5 + side * rise * (math.cos(t - middle) - math.cos(half))
    a, b = (model.add_point(*place(middle + s * half, 5)) for s in (-1, 1))
    cut = lambda start, end, side, way: model.add_curve(start, end, EllipticArc(
        (0.0, 0.0, 5 - side * rise * math.cos(half)), (5.0, 0.0, side * rise * math.cos(middle)), (0.0, deep, side * rise * math.sin(middle)), middle - way * half, 2 * way * half))
    ring = (OrientedEdge(cut(a, b, 1, 1), True), OrientedEdge(cut(b, a, -1, -1), True))
    model._put_entity("face", replace(model.faces[face], holes=(ring,)))
    assert model.validate_topology() == ()
    monkeypatch.setattr(GeometryModel, "project_to_face_many", None)
    for t in np.linspace(middle - .37, middle + .37, 23):
        for side in (-1, 1):
            inside, outside = place(t, edge(t, side) - side * 7e-4), place(t, edge(t, side) + side * 7e-4)
            rim = np.array([place(at, edge(at, side)) for at in t + np.linspace(-1e-3, 1e-3, 2001)])
            assert CurvedPlate(model, face).nearest([inside, outside])[1] == pytest.approx([np.linalg.norm(rim - inside, axis=1).min(), 0], abs=1e-6)


@pytest.mark.parametrize("ranges", [((0, 1), (0, .75)), ((.2, .8), (0, 1)), ((.9, .1), (.6, .3))])
def test_a_wall_that_is_larger_than_what_is_stored_of_it(ranges, monkeypatch):
    model, face, place = wall((0, 9, 3), 5, -.5, 1, False, ranges)
    assert model.validate_topology() == ()
    monkeypatch.setattr(GeometryModel, "project_to_face_many", None)
    t = .43
    normal = np.cross((-5 * math.sin(t), 5 * math.cos(t), 0), (0, 9, 3))
    points = [place(t + .5, .5) + gap * normal / np.linalg.norm(normal) for gap in (7e-4, -7e-4, 0)]
    assert CurvedPlate(model, face).nearest(points)[1] == pytest.approx([7e-4, 7e-4, 0], abs=1e-8)


def test_a_line_beside_the_plane_needs_no_measurement(monkeypatch):
    """A stiffener 0.4 mm above a deck cannot come onto it, whatever openings the deck has."""
    model = GeometryModel()
    plate = flat_plate(model, model.add_plate(model.add_points([(0, 0, 0), (8, 0, 0), (8, 5, 0), (0, 5, 0)])))
    asked, real = [], type(plate).nearest
    monkeypatch.setattr(type(plate), "nearest", lambda self, points: asked.append(1) or real(self, points))
    for way in (1, -1):
        assert plate.first_contact((1, 1, way * 4e-4), (7, 1, way * 4e-4)) is None and plate.first_contact((1, 1, way * 4e-4), (7, 1, way)) is None
    assert not asked
    assert plate.first_contact((1, 1, 4e-4), (7, 1, -4e-4)) == pytest.approx(3) and plate.first_contact((1, 1, 0), (7, 1, 1)) == 0
    assert plate.first_contact((1, 1, .9 * plate.tolerance), (7, 1, 1)) == 0


def test_a_line_through_the_plane_looks_at_the_near_openings_only(monkeypatch):
    """The first contact of random lines is the one that all sides give, and a slightly inclined stiffener is measured at a few places."""
    model, random = GeometryModel(), np.random.default_rng(7)
    face, holes = model.add_plate(model.add_points([(0, 0, 0), (8, 0, 0), (8, 5, 0), (0, 5, 0)])), []
    for x, y in ((x, y) for x in (1, 2.5, 4, 5.5, 7) for y in (1, 2.5, 4)):
        ring = model.add_points([(x + .3, y, 0), (x, y + .3, 0), (x - .3, y, 0), (x, y - .3, 0)])
        holes.append(tuple(OrientedEdge(model.add_arc(ring[k], ring[k + 1], ring[(k + 2) % 4]), True) for k in (0, 2)))
    model._put_entity("face", replace(model.faces[face], holes=tuple(holes)))
    plate = flat_plate(model, face)
    asked, real, touched = [], type(plate).nearest, 0
    monkeypatch.setattr(type(plate), "nearest", lambda self, points: asked.append(len(points)) or real(self, points))
    assert plate.first_contact((2, 1.75, 4e-4), (5, 1.75, -4e-4)) == pytest.approx(1.5) and sum(asked) <= 12
    lows, highs = plate._lows, plate._highs
    for number in range(400):
        ends = random.uniform((-1, -1, 0), (9, 6, 0), (2, 3))
        ends[:, 2] = random.choice([(0, 0), (1e-3, -2e-3), (4e-4, 0), (0, 1), (2, -1), (5e-10, 5e-10)])
        if number % 4 == 0:
            ends[0, :2] = random.choice([1, 2.5, 4]) + .3, random.choice([1, 2.5, 4])                              # on a rim
        plate._lows, plate._highs = lows, highs
        found = plate.first_contact(*ends)
        plate._lows, plate._highs = lows - 1e6, highs + 1e6
        assert found == plate.first_contact(*ends)
        touched += found is not None
    assert touched > 200


@pytest.mark.parametrize("round_wall", [False, True])
def test_the_box_of_a_panel_that_is_cut_from_a_larger_wall(round_wall):
    """It has every place of the panel, and not the whole wall; a full ring has all of it."""
    model = GeometryModel()
    a, b = (5.0, 5.0) if round_wall else (8.0, 5.0)
    wall = (Cylinder((0, 0, 0), (0, 0, 1), (1, 0, 0), 5.0, 16.0) if round_wall else
            ExtrudedSurface(EllipseDirectrix((0, 0, 0), (a, 0, 0), (0, b, 0), 0.0, 2 * math.pi), (0, 0, 16)))
    place = lambda t, z: (a * math.cos(t), b * math.sin(t), z)
    for low, high, bottom, top in ((.3, .9, 2, 4), (2.9, 3.4, 0, 16), (4.5, 6.1, 7, 7.5)):
        p, q, r, s = model.add_points([place(low, bottom), place(high, bottom), place(high, top), place(low, top)])
        rim = lambda i, j, z: model.add_curve(i, j, EllipticArc((0.0, 0.0, float(z)), (a, 0.0, 0.0), (0.0, b, 0.0), low, high - low))
        face = model.add_face([rim(p, q, bottom), model.add_line(q, r), rim(s, r, top), model.add_line(s, p)], surface=wall)
        plate = CurvedPlate(model, face)
        inside = np.array([place(t, z) for t in np.linspace(low, high, 101) for z in np.linspace(bottom, top, 5)])
        lower, upper = plate.box()
        assert (lower <= inside).all() and (inside <= upper).all()
        assert np.abs(np.array([lower - inside.min(axis=0), upper - inside.max(axis=0)])).max() < .2
        # A line along the wall is measured as its points one by one.
        line = np.array([place((low + high) / 2, z) for z in np.linspace(bottom - .3, top + .3, 40)]) * (1.0001, 1.0001, 1)
        assert np.allclose(plate.nearest(line)[1], [plate.nearest(point)[1][0] for point in line], rtol=0, atol=1e-12)


def test_a_narrow_panel_of_a_slanted_wall_gives_the_nearest_place():
    """Only a part of the profile is square to a place on it; the rest of the profile must not replace the answer."""
    random, checked = np.random.default_rng(9), 0
    cases = [(8.0, 2.0, (0.0, 9.0, 3.0), -.5, 5.3, .45, .5, [(7.6, 4.5, 1.8)])]
    for _ in range(12):
        low, bottom = random.uniform(-.6, 1), random.uniform(0, .8)
        cases.append((random.uniform(2, 9), random.uniform(1, 9), tuple(random.uniform((-9, -9, 2), (9, 9, 9))), low, low + random.uniform(1, 5.5),
                      bottom, bottom + random.uniform(.002, .2), None))
    for a, b, vector, low, high, bottom, top, points in cases:
        model, way = GeometryModel(), np.array(vector)
        wall = ExtrudedSurface(EllipseDirectrix((0, 0, 0), (a, 0, 0), (0, b, 0), low, high - low), vector)
        profile = lambda t: np.stack([a * np.cos(t), b * np.sin(t), 0 * t], axis=-1)
        p, q, r, s = model.add_points([tuple(profile(np.float64(t)) + v * way) for t, v in ((low, bottom), (high, bottom), (high, top), (low, top))])
        rim = lambda i, j, v: model.add_curve(i, j, EllipticArc(tuple(v * way), (a, 0.0, 0.0), (0.0, b, 0.0), low, high - low))
        try:
            plate = CurvedPlate(model, model.add_face([rim(p, q, bottom), model.add_line(q, r), rim(s, r, top), model.add_line(s, p)], surface=wall))
        except GeometryError:
            assert points is None                                  # the first panel is the one that was wrong
            continue
        if points is None:
            points = profile(random.uniform(low, high, 6)) + np.outer(random.uniform(bottom, top, 6), way) + random.normal(size=(6, 3)) * [[.01], [.01], [.3], [.3], [2], [2]]
        for point in np.asarray(points, dtype=float):
            def off(t):
                feet = profile(t)
                share = np.clip((point - feet) @ way / (way @ way), bottom, top)
                return np.linalg.norm(feet + share[:, None] * way - point, axis=1)
            places = np.linspace(low, high, 8001)
            at = off(places)
            wide, best = np.pad(at, 1, constant_values=np.inf), at.min()
            for dip in np.flatnonzero((at <= wide[:-2]) & (at <= wide[2:])):
                near = np.linspace(places[max(dip - 1, 0)], places[min(dip + 1, 8000)], 2001)
                best = min(best, off(near).min())
            assert plate.nearest(point)[1][0] == pytest.approx(best, abs=1e-8) and plate.at_least(point)[0] <= best + 1e-9
            checked += 1
    assert checked > 50


def test_a_line_that_stays_off_a_cylinder_or_cone():
    random, off = np.random.default_rng(4), 0
    for surface in (Cylinder((1, 2, 3), (0, 0, 1), (1, 0, 0), 5.0, 6.0, 0.0, 1.5), Cone((1, 2, 3), (0, 0, 1), (1, 0, 0), 5.0, 3.0, 6.0, 0.0, 1.5)):
        model = GeometryModel()
        corners = model.add_points([tuple(surface.evaluate(*uv)) for uv in ((0, 0), (1, 0), (1, 1), (0, 1))])
        a, b, c, d = corners
        middle = [model.add_point(*surface.evaluate(.5, v)) for v in (0, 1)]
        plate = CurvedPlate(model, model.add_face([model.add_arc(a, middle[0], b), model.add_line(b, c), model.add_arc(c, middle[1], d), model.add_line(d, a)],
                                                  surface=surface))
        for number in range(400):
            ends = np.array([surface.evaluate(*random.uniform(0, 1, 2)) for _ in range(2)])
            ends = ends + random.choice([0, 2e-9, 2e-5, .1, 3]) * random.normal(size=(2, 3)) if number % 2 else np.array(
                [surface.evaluate(.3, v) for v in (.1, .9)]) + random.choice([-1, 1]) * random.choice([5e-10, 2e-5]) * np.array((math.cos(.45), math.sin(.45), 0))
            places = ends[0] + np.linspace(0, 1, 2001)[:, None] * (ends[1] - ends[0])
            distances, sides = plate._chart(places)[3], np.sign(np.hypot(*(places - surface.origin)[:, :2].T) - plate._chart(places)[4])
            if plate.off_line(*ends):
                off += 1
                assert distances.min() > plate._model.tolerance.length and len(set(sides)) == 1
            else:
                assert distances.min() < 1e-2                      # near it, or through it
    assert off > 200


@pytest.mark.parametrize("turn", [(-1.2, 1.36), (-.05, 2.51), (-2.51, .05), (0, 2.5), (-1.2, 1.2)])
@pytest.mark.parametrize("up", [1, -1])
def test_a_slanted_cut_that_goes_past_the_stored_wall(up, turn):
    """Its highest place is between two of the places that the outline is known by."""
    model = GeometryModel()
    low, high = math.pi / 2 + turn[0], math.pi / 2 + turn[1]
    place = lambda t, z, off=0.0: (5 * math.cos(t), (3 + off) * math.sin(t), up * z)
    cut = lambda t: 5 + 4 * math.sin(t)
    a, b, c, d = model.add_points([place(low, 0), place(high, 0), place(high, cut(high)), place(low, cut(low))])
    foot = model.add_curve(a, b, EllipticArc((0.0, 0.0, 0.0), (5.0, 0.0, 0.0), (0.0, 3.0, 0.0), low, high - low))
    middle = (low + high) / 2                                      # the cut is a circle with radius 5
    top = model.add_arc(d, model.add_point(*place(middle, cut(middle))), c)
    face = model.add_face([foot, model.add_line(b, c), top, model.add_line(d, a)], surface=ExtrudedSurface(
        EllipseDirectrix((0, 0, 0), (5, 0, 0), (0, 3, 0), low, high - low), (0, 0, 6 * up)))
    plate = CurvedPlate(model, face)
    for z in (4.0, 8.0, 8.99, 8.998, 8.9999):
        point = place(math.pi / 2, z, 7e-4)
        assert plate.nearest(point)[1][0] == pytest.approx(7e-4, abs=1e-8) and plate.at_least(point)[0] == pytest.approx(7e-4, abs=1e-8)
    lower, upper = plate.box()
    assert max(abs(lower[2]), abs(upper[2])) >= 9


@pytest.mark.parametrize("ranges", [{}, {"v_range": (1, 0)}, {"u_range": (1, 0)}, {"u_range": (1, 0), "v_range": (1, 0)}])
def test_a_place_just_inside_the_rim_of_a_slanted_wall(ranges):
    """Square to it are only places of the profile between two of those that it is known by."""
    model, way = GeometryModel(), np.array((0.0, 9.0, 3.0))
    profile = lambda t: np.array((8 * math.cos(t), 12 * math.sin(t), 0.0))
    p, q, r, s = model.add_points([tuple(profile(t) + v * way) for t, v in ((0, 0), (5.4, 0), (5.4, 1), (0, 1))])
    rim = lambda i, j, v: model.add_curve(i, j, EllipticArc(tuple(v * way), (8.0, 0.0, 0.0), (0.0, 12.0, 0.0), 0.0, 5.4))
    face = model.add_face([rim(p, q, 0.0), model.add_line(q, r), rim(s, r, 1.0), model.add_line(s, p)], surface=ExtrudedSurface(
        EllipseDirectrix((0, 0, 0), (8, 0, 0), (0, 12, 0), 0.0, 5.4), tuple(way), **ranges))
    plate, size = CurvedPlate(model, face), np.linalg.norm(way)
    for t in (*np.linspace(.2, 5.2, 40), math.pi / 2, 1.5, 1.6, 3 * math.pi / 2):
        along = np.array((-8 * math.sin(t), 12 * math.cos(t), 0.0))
        out = np.cross(along, way) / np.linalg.norm(np.cross(along, way))
        for share in (4e-4 / size, 1 - 4e-4 / size, 1 - 1e-5, .5):
            on = profile(t) + share * way
            for gap in (0.0, 9.5e-4, -9.5e-4):
                assert plate.nearest(on + gap * out)[1][0] == pytest.approx(abs(gap), abs=1e-8)
                assert plate.at_least(on + gap * out)[0] <= abs(gap) + 1e-8


def test_a_rim_of_a_slanted_wall_can_be_nearer_than_a_foot_on_it():
    """Square to a point past the rim are only places far off; the rim beside it is nearer."""
    random, near = np.random.default_rng(21), 0
    for _ in range(30):
        a, b, low = random.uniform(2, 9), random.uniform(2, 9), random.uniform(-.6, 1)
        high, way = low + random.uniform(3, 5.5), random.uniform((-9, -9, 2), (9, 9, 9))
        profile = lambda t: np.stack([a * np.cos(t), b * np.sin(t), 0 * t], axis=-1)
        model = GeometryModel()
        p, q, r, s = model.add_points([tuple(profile(np.float64(t)) + v * way) for t, v in ((low, 0), (high, 0), (high, 1), (low, 1))])
        rim = lambda i, j, v: model.add_curve(i, j, EllipticArc(tuple(v * way), (a, 0.0, 0.0), (0.0, b, 0.0), low, high - low))
        plate = CurvedPlate(model, model.add_face([rim(p, q, 0.0), model.add_line(q, r), rim(s, r, 1.0), model.add_line(s, p)], surface=ExtrudedSurface(
            EllipseDirectrix((0, 0, 0), (a, 0, 0), (0, b, 0), low, high - low), tuple(way), v_range=((0, 1), (1, 0))[_ % 2])))
        places = np.concatenate([[low, high], random.uniform(low, high, 10)])
        for past in (1e-4, 2e-3):
            points = np.concatenate([profile(places) + (1 + past) * way, profile(places) - past * way])
            distances = plate.nearest(points)[1]
            assert (distances <= past * np.linalg.norm(way) + 1e-9).all() and np.allclose(plate.at_least(points), distances, atol=1e-9, rtol=0)
            near += len(points)
    assert near == 1440


def test_other_openings_are_not_measured(monkeypatch):
    """Of 40 oval openings only the four quarters of the near one are; the answers are the same as with it alone."""
    import anygeometry.flat_plates as module

    def deck(centres):
        model = GeometryModel()
        face, holes = model.add_plate(model.add_points([(0, 0, 0), (40, 0, 0), (40, 16, 0), (0, 16, 0)])), []
        for x, y in centres:
            ring = model.add_points([(x + .6 * math.cos(k * math.pi / 2), y + .35 * math.sin(k * math.pi / 2), 0) for k in range(4)])
            holes.append(tuple(OrientedEdge(model.add_curve(ring[k], ring[(k + 1) % 4], EllipticArc(
                (float(x), float(y), 0.0), (.6, 0.0, 0.0), (0.0, .35, 0.0), k * math.pi / 2, math.pi / 2)), True) for k in range(4)))
        model._put_entity("face", replace(model.faces[face], holes=tuple(holes)))
        return flat_plate(model, face)

    many, one = deck([(3 + 3 * k, 2 + 3 * j) for j in range(4) for k in range(10)]), deck([(12, 5)])
    points = np.random.default_rng(2).uniform((11.2, 4.5, -.1), (12.8, 5.5, .1), (200, 3))
    expected, measured, real = one.nearest(points), [], module._on_curve
    monkeypatch.setattr(module, "_on_curve", lambda *items, **more: measured.append(1) or real(*items, **more))
    found = many.nearest(points)
    assert np.allclose(found[1], expected[1], atol=1e-12) and np.allclose(found[0], expected[0], atol=1e-9) and len(measured) <= 8


def test_the_other_side_of_an_oval_wall_with_an_opening():
    """The nearest place of the whole wall is in the opening, the nearest of the face is across from it."""
    model, face, place = tank("oval", -2.2, 4.4)
    corners = [model.add_point(*place(*corner)) for corner in ((.8, 2), (2.15, 2), (2.15, 8), (.8, 8))]
    side = lambda a, b, first, sweep, up: model.add_curve(a, b, EllipticArc((0.0, 0.0, up), (5.0, 0.0, 0.0), (0.0, 2.0, 0.0), first, sweep))
    ring = [side(corners[0], corners[1], .8, 1.35, 2.0), model.add_line(corners[1], corners[2]), side(corners[2], corners[3], 2.15, -1.35, 8.0), model.add_line(corners[3], corners[0])]
    model._put_entity("face", replace(model.faces[face], holes=(tuple(OrientedEdge(edge, True) for edge in ring),)))
    nearest, distance = CurvedPlate(model, face).nearest([(0, .1, 5)])
    assert distance == pytest.approx([2.1], abs=1e-6) and nearest[0] == pytest.approx((0, -2, 5), abs=1e-3)


@pytest.mark.parametrize("kind", ["plane", "ruled", "nurbs"])
def test_a_flat_plate_on_another_surface_with_a_round_opening(kind):
    """It is measured as one on a plane: 0.75 mm inside the rim, where chords lie across the opening."""
    model = GeometryModel()
    face = model.add_plate(model.add_points([(0, 0, 0), (10, 0, 0), (10, 10, 0), (0, 10, 0)]))
    rim = lambda t, r=2.0: (5 + r * math.cos(t), 5 + r * math.sin(t), 0)
    ring = model.add_points([rim(k * math.pi / 2) for k in range(4)])
    holes = tuple(OrientedEdge(model.add_arc(ring[k], model.add_point(*rim((k + .5) * math.pi / 2)), ring[(k + 1) % 4]), True) for k in range(4))
    knots = (0, 0, 1, 1)
    flat = {"plane": {}, "ruled": {"surface": RuledSurface([(0, 0, 0), (10, 0, 0)], [(0, 10, 0), (10, 10, 0)])},
            "nurbs": {"surface": None, "parameterization": NurbsSurface(1, 1, knots, knots, (((0, 0, 0), (0, 10, 0)), ((10, 0, 0), (10, 10, 0))))}}[kind]
    model._put_entity("face", replace(model.faces[face], holes=(holes,), **flat))
    for ours in (flat_plate(model, face), CurvedPlate(model, face)):
        assert ours.nearest([rim(math.pi / 64, 2 - 7.5e-4)])[1] == pytest.approx(7.5e-4, abs=1e-12)
    if kind == "nurbs":                                                                       # one that bulges is not flat
        bulged = NurbsSurface(2, 1, (0, 0, 0, 1, 1, 1), knots, tuple(((x, 0, up), (x, 10, up)) for x, up in ((0, 0), (5, 1), (10, 0))))
        model._put_entity("face", replace(model.faces[face], parameterization=bulged))
        assert flat_plate(model, face) is None


def test_the_tip_of_a_cone_with_one_rim_is_part_of_it():
    """Between its sides a cone has no highest point, but here only the rim is a side."""
    model = GeometryModel()
    ring = [model.add_point(math.cos(k * math.pi / 4), math.sin(k * math.pi / 4), 0) for k in range(8)]
    face = model.add_face([model.add_arc(ring[k], ring[k + 1], ring[(k + 2) % 8]) for k in (0, 2, 4, 6)],
                          surface=Cone((0, 0, 0), (0, 0, 1), (1, 0, 0), 1.0, 0.0, 2.0))
    assert CurvedPlate(model, face).at_least([(.5, 0, 1), (0, 0, 2)]) == pytest.approx([0, 0], abs=1e-12)


def test_the_other_branch_of_a_notch_can_be_nearer_than_its_chord():
    model = GeometryModel()
    a, b, c, d = model.add_points([(-1, 0, 0), (2, -3, 0), (2, 4, 0), (-1, 4, 0)])
    bow = NurbsCurve(2, (0, 0, 0, 1, 1, 1), ((-1, 0, 0), (.5, 3, 0), (2, -3, 0)))
    face = model.add_face([model.add_curve(a, b, bow), model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)])
    fine = np.asarray(bow.evaluate(np.linspace(0, 1, 200001)))
    for x in (-6e-6, 6e-6, 1e-3, .3):
        found, distance = flat_plate(model, face).nearest([(x, 0, 0)])
        assert distance[0] == pytest.approx(np.linalg.norm(fine - (x, 0, 0), axis=1).min(), abs=1e-9)
        assert np.linalg.norm(found[0] - (x, 0, 0)) == pytest.approx(distance[0], abs=1e-12)


def test_retained_lines_are_straight_sides():
    """As cuts leave them."""
    model = GeometryModel()
    corners = [(0., 0., 0.), (10., 0., 0.), (10., 10., 0.), (0., 10., 0.)]
    ring = model.add_points(corners)
    face = model.add_face([model.add_curve(ring[k], ring[(k + 1) % 4], LineRange(corners[k], corners[(k + 1) % 4])) for k in range(4)])
    assert flat_plate(model, face).decides((-1, 5, 0), (3, 5, 0)) and flat_plate(model, face).first_contact((-1, 5, 0), (3, 5, 0)) == pytest.approx(1, abs=1e-12)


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
    level = CoonsSurface(*(np.array(side, dtype=float) for side in (
        [(0, 0, 0), (4, 0, 0)], [(4, 0, 0), (4, 4, 0)], [(0, 4, 0), (4, 4, 0)], [(0, 0, 0), (0, 4, 0)])))
    model._put_entity("face", replace(model.faces[face], surface=level))
    assert flat_plate(model, face).nearest([(2, 2, .1)])[1] == pytest.approx(.1)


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
