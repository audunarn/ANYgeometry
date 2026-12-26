"""The closest boundary point of a face searches only the elliptical edges that can still hold it; the answer is the
one of searching every edge in loop order."""

import math
import warnings

import numpy as np
import pytest

from anygeometry import EntityRef, GeometryError, GeometryModel
from anygeometry import model as model_module
from anygeometry.editing import translate_entities
from anygeometry.exact_curves import EllipticArc, project_analytic_curve


def _reference(model, face_id, point):
    best = None
    face = model.faces[face_id]
    for loop in (face.loop,) + face.holes:
        for item in loop:
            candidate, _parameter, distance = model.closest_edge_point(item.edge, point)
            if best is None or distance < best[0]:
                best = (distance, candidate)
    return best[1]


def _face(curves):
    """A face whose loop is ``curves`` end to end, with a straight edge wherever the next curve starts elsewhere."""
    model, points = GeometryModel(), []

    def vertex(place):
        for known, vertex_id in points:
            if np.linalg.norm(known-place) < 1e-9*(1.+np.linalg.norm(place)):
                return vertex_id
        points.append((place, model.add_point(*map(float, place))))
        return points[-1][1]

    ends = [[vertex(place) for place in curve.evaluate((0., 1.))] for curve in curves]
    edges = []
    for index, (curve, (start, end)) in enumerate(zip(curves, ends)):
        edges.append(model.add_curve(start, end, curve))
        following = ends[(index+1) % len(ends)][0]
        if following != end:
            edges.append(model.add_line(end, following))
    return model, model.add_face(edges)


def _ring(count, *, centre=(0., 0., 0.), u=(2., 0., 0.), v=(0., 1., 0.), start=0.):
    step = math.tau/count
    return _face([EllipticArc(centre, u, v, start+index*step, step) for index in range(count)])


def _slot():
    """Two elliptic ends joined by straight sides, tilted out of every coordinate plane."""
    u, v = np.array((.6, .2, .3)), np.array((-.3, 1.1, .5))
    way = 4.*u/np.linalg.norm(u)
    return _face([EllipticArc(tuple(way), tuple(u), tuple(v), -math.pi/2, math.pi),
                  EllipticArc((0., 0., 0.), tuple(u), tuple(v), math.pi/2, math.pi)])


def _models():
    yield _ring(3)
    yield _ring(5, u=(2., .3, .1), v=(-.2, 1., .7))                         # axes that are not orthogonal
    yield _ring(12, centre=(40., -25., 300.), start=1.)
    yield _ring(6, u=(2e-3, 0., 0.), v=(0., 1e-3, 0.))
    yield _ring(7, u=(2e4, 0., 0.), v=(0., 1e4, 3e3))
    yield _slot()


def _queries(model, face_id, seed):
    rng = np.random.default_rng(seed)
    corners = np.array([model.vertex_position(v) for v in sorted(model.vertices)])
    low, high = corners.min(axis=0), corners.max(axis=0)
    size = float(np.linalg.norm(high-low))
    yield from rng.uniform(low-.5*size, high+.5*size, (25, 3))
    yield from corners                                                       # two edges are equally near
    for scale in (1e-12, 1e-7, 1e-3, .1):
        yield from corners[rng.integers(len(corners), size=6)] + rng.normal(scale=scale*size, size=(6, 3))
    for item in model.faces[face_id].loop:                                   # on an edge, and just beside it
        on = model.sample_edge(item.edge, np.array((.37,)))[0]
        yield on
        yield on + rng.normal(scale=1e-6*size, size=3)
    yield corners.mean(axis=0)
    yield corners.mean(axis=0) + 100.*size


def _searched(monkeypatch):
    seen, original = [], GeometryModel.closest_edge_point

    def counted(self, edge_id, target):
        seen.append(edge_id)
        return original(self, edge_id, target)

    monkeypatch.setattr(GeometryModel, "closest_edge_point", counted)
    return seen


def test_the_answer_is_the_loop_order_winner_bit_for_bit():
    for seed, (model, face_id) in enumerate(_models()):
        for point in _queries(model, face_id, seed):
            assert model._closest_face_boundary_point(face_id, point).tobytes() \
                == _reference(model, face_id, point).tobytes()


def test_the_far_elliptical_edges_are_not_searched(monkeypatch):
    model, face_id = _ring(12)
    edge = model.faces[face_id].loop[3].edge
    point = 1.01*model.sample_edge(edge, np.array((.5,)))[0]
    seen = _searched(monkeypatch)
    model._closest_face_boundary_point(face_id, point)
    assert edge in seen and len(seen) <= 3


def test_the_far_elliptical_edges_of_a_hole_are_not_searched(monkeypatch):
    model, face_id = _slot()
    inner = [EllipticArc((0., 0., 0.), (.1, 0., 0.), (0., .1, 0.), index*math.pi/2, math.pi/2) for index in range(4)]
    vertices = [model.add_point(*map(float, curve.evaluate(np.array((0.,)))[0])) for curve in inner]
    hole = [model.add_curve(vertices[i], vertices[(i+1) % 4], curve) for i, curve in enumerate(inner)]
    face = model.faces[face_id]
    # The search reads the loops only: the hole need not lie on the plate.
    object.__setattr__(face, "holes", (tuple(model._order_loop(hole)),))
    for point in ((.2, .01, 0.), (.02, .2, .1), (3., 1., 1.), (0., 0., 0.)):
        assert model._closest_face_boundary_point(face_id, point).tobytes() == _reference(model, face_id, point).tobytes()
    seen = _searched(monkeypatch)
    model._closest_face_boundary_point(face_id, (.2, .15, 0.))
    assert len([edge for edge in seen if edge in hole]) <= 1


def _half_ellipse_on_a_rectangle(first):
    """The top of the ellipse and the bottom of the rectangle are both 1 away from the origin."""
    model = GeometryModel()
    a, b, c, d = (model.add_point(x, y, 0.) for x, y in ((2., 0.), (-2., 0.), (-2., -1.), (2., -1.)))
    edges = [model.add_curve(a, b, EllipticArc((0., 0., 0.), (2., 0., 0.), (0., 1., 0.), 0., math.pi)),
             model.add_line(b, c), model.add_line(c, d), model.add_line(d, a)]
    return model, model.add_face(edges[first:]+edges[:first]), edges


@pytest.mark.parametrize("first", [0, 1, 2, 3])
def test_edges_that_are_equally_near_go_to_the_first_in_the_loop(first):
    model, face_id, edges = _half_ellipse_on_a_rectangle(first)
    distances = [model.closest_edge_point(edge, (0., 0., 0.))[2] for edge in edges]
    assert distances[0] == distances[2] == 1.
    order = [item.edge for item in model.faces[face_id].loop]
    found = model._closest_face_boundary_point(face_id, (0., 0., 0.))
    assert found.tobytes() == _reference(model, face_id, (0., 0., 0.)).tobytes()
    assert found[1] == (1. if order.index(edges[0]) < order.index(edges[2]) else -1.)


@pytest.mark.parametrize("first", [0, 1, 2, 3])
@pytest.mark.parametrize("lost", [0, 1, 2, 3])
def test_a_distance_that_is_not_a_number_leaves_the_loop_order_winner(monkeypatch, first, lost):
    model, face_id, edges = _half_ellipse_on_a_rectangle(first)
    original = GeometryModel.closest_edge_point

    def losing(self, edge_id, target):
        found = original(self, edge_id, target)
        return (found[0], found[1], math.nan) if edge_id == edges[lost] else found

    monkeypatch.setattr(GeometryModel, "closest_edge_point", losing)
    found = model._closest_face_boundary_point(face_id, (0., 0., 0.))
    assert found.tobytes() == _reference(model, face_id, (0., 0., 0.)).tobytes()


def test_the_bound_never_exceeds_the_distance_of_the_search():
    rng = np.random.default_rng(29)
    kept = 0
    for trial in range(400):
        size = 10.**rng.uniform(-4, 5)
        u, v = rng.normal(size=(2, 3))*size
        v *= 10.**rng.uniform(-3, 0)
        centre = rng.normal(size=3)*10.**rng.uniform(-3, 6)
        sweep = rng.choice((-1., 1.))*rng.uniform(1e-3, math.tau)
        start = rng.uniform(-50., 50.) if trial % 2 else rng.choice((-1., 1.))*10.**rng.uniform(1.5, 6)
        curve = EllipticArc(tuple(centre), tuple(u), tuple(v), start, sweep)
        points = curve.evaluate(np.linspace(0., 1., 400))
        for target in (centre + rng.normal(size=3)*size*3., points[rng.integers(400)],
                       points[0] + rng.normal(size=3)*size*1e-8):
            bound = model_module._ellipse_distance_bound(curve, target)
            assert bound is not None
            margin = 5e-7*(np.linalg.norm(centre) + np.linalg.norm(u) + np.linalg.norm(v))
            nearest = min(np.linalg.norm(points-target, axis=1).min(), project_analytic_curve(curve, target, 1e-9*size)[2])
            assert bound <= max(nearest - margin, 0.)
            kept += bound > 0.
    assert kept > 200


@pytest.mark.parametrize("curve, target", [
    (EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.), 1e15, 1.), (5., 0., 0.)),      # angles too coarse for a box
    (EllipticArc((0., 0., 0.), (1e120, 0., 0.), (0., 1e120, 0.)), (5., 0., 0.)),          # squares overflow
    (EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), (1e200, 0., 0.)),
    (EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), (math.inf, 0., 0.)),
    (EllipticArc((0., 0., 0.), (1., 0., 0.), (0., 1., 0.)), (math.nan, 0., 0.)),
])
def test_an_edge_outside_the_range_of_the_bound_is_searched(curve, target):
    assert model_module._ellipse_distance_bound(curve, np.array(target)) is None


def test_a_caller_that_watches_for_underflow_gets_every_search(monkeypatch):
    model, face_id = _ring(6)
    seen = _searched(monkeypatch)
    with np.errstate(under="warn"):
        model._closest_face_boundary_point(face_id, (3., 0., 0.))
    assert len(seen) == 6


@pytest.mark.parametrize("point", [(math.nan, 0., 0.), (0., math.inf, 0.), (0., 0.), ((0., 0., 0.),)])
def test_a_bad_point_is_still_refused(point):
    model, face_id = _ring(6)
    with pytest.raises(GeometryError, match="finite 3-vector"):
        model._closest_face_boundary_point(face_id, point)


def test_a_refusal_counts_only_on_an_edge_that_can_hold_the_answer(monkeypatch):
    model, face_id = _ring(12)
    near, far = model.faces[face_id].loop[0].edge, model.faces[face_id].loop[6].edge
    point = 1.01*model.sample_edge(near, np.array((.5,)))[0]
    expected, original, refused = _reference(model, face_id, point), GeometryModel.closest_edge_point, set()

    def refusing(self, edge_id, target):
        if edge_id in refused:
            raise GeometryError("no certified root")
        return original(self, edge_id, target)

    monkeypatch.setattr(GeometryModel, "closest_edge_point", refusing)
    refused.add(far)
    assert model._closest_face_boundary_point(face_id, point).tobytes() == expected.tobytes()
    refused.add(near)
    with pytest.raises(GeometryError, match="no certified root"):
        model._closest_face_boundary_point(face_id, point)


def test_a_moved_face_gets_new_boxes():
    model, face_id = _ring(6)
    model._closest_face_boundary_point(face_id, (0., 1.3, .2))
    translate_entities(model, [EntityRef("face", face_id)], (5., 0., 0.))
    for point in ((0., 1.3, .2), (5., 2., 0.), (3.1, .1, 0.), (7.2, -.1, 0.)):
        found = model._closest_face_boundary_point(face_id, point)
        assert found.tobytes() == _reference(model, face_id, point).tobytes()
        assert found[0] > 2.9


@pytest.mark.parametrize("size", [1e80, 1e99])
def test_the_bound_neither_raises_nor_warns_whatever_the_caller_watches_for(size):
    with np.errstate(all="ignore"):
        curve = EllipticArc((0., 0., 0.), (size, 0., 0.), (0., size, 0.), 0., math.pi/2)
    for state in (dict(), dict(over="raise", invalid="raise", divide="raise")):
        model_module._ellipse_box.cache_clear()
        with np.errstate(**state), warnings.catch_warnings():
            warnings.simplefilter("error")
            assert model_module._ellipse_distance_bound(curve, np.zeros(3)) == 0.
            assert model_module._ellipse_distance_bound(curve, np.array((-size, 0., 0.))) > .9*size
