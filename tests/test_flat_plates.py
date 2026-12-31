"""Distances from flat plates, and where a line first comes onto one (``anygeometry.flat_plates``)."""
from dataclasses import replace
import math

import numpy as np
import pytest

from anygeometry import GeometryError, GeometryModel, OrientedEdge
from anygeometry.flat_plates import flat_plate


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
