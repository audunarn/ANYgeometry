"""Distances from flat plates, and where a line first comes onto one (``anygeometry.flat_plates``)."""
from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge
from anygeometry.exact_curves import EllipticArc
from anygeometry.flat_plates import flat_plate
from anygeometry.nurbs import NurbsCurve
from anygeometry.surfaces import CoonsSurface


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
    assert found is None if length is None else found == pytest.approx(length, abs=2e-7)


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
