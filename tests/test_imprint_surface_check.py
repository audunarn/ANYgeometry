"""An imprint whose quadric edge computes points off its two supports is refused (owner decision 220).

The models are an elliptic wall (two half profiles) crossed by a pipe whose axis lies in the profile's mid plane.
Next to a fold on the profile the evaluator used to divide two rounding errors, and gave edge points 45 to 22,000 units
away from the pipe. These imprints were refused. The evaluator now takes the other form of the root there
(``quadric_curves.base_fold``), so they are applied, and their edges and pieces are checked here against formulas that
do not use the library. The refusal is tested on the same models with the old formula, whose points really are off,
and on a transformed curve that is off as it stands.
"""
import math
import sys
from dataclasses import replace
from fractions import Fraction
from types import SimpleNamespace

import numpy as np
import pytest

from anygeometry import (GeometryError, GeometryModel, apply_imprint, batch_intersections, plan_imprint,
                         query_intersection)
from anygeometry import _imprint_surface_check, quadric_curves
from anygeometry._imprint_surface_check import quadric_edges, require_new_edges_on_supports
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.curves import Arc
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.model import OrientedEdge
from anygeometry.quadric_algebra import QuadricSupport, RuledSupport
from anygeometry.quadric_curves import IDENTITY, QuadricIntersectionCurve
from anygeometry.serialization import to_dict
from anygeometry.structural import ConnectionIntent
from anygeometry.surfaces import ExtrudedSurface


def wall_and_pipe(A, B, rr, sh, phi):
    R, offset = rr * B, sh * B
    H = 3 * R
    m = GeometryModel()
    walls = []
    for k in range(2):
        def arc(z):
            return EllipticArc((0, 0, z), (A, 0, 0), (0, B, 0), phi + k * math.pi, math.pi)
        low, high = arc(-H), arc(H)
        if k == 0:
            a0, a1 = m.add_point(*low.evaluate(0.)), m.add_point(*low.evaluate(1.))
            b0, b1 = m.add_point(*high.evaluate(0.)), m.add_point(*high.evaluate(1.))
            l0, l1 = m.add_line(a0, b0), m.add_line(a1, b1)
        s0, s1, t0, t1 = (a0, a1, b0, b1) if k == 0 else (a1, a0, b1, b0)
        L0, L1 = (l0, l1) if k == 0 else (l1, l0)
        bottom, top = m.add_curve(s0, s1, low), m.add_curve(t0, t1, high)
        surface = ExtrudedSurface(EllipseDirectrix((0, 0, 0), (A, 0, 0), (0, B, 0), phi + k * math.pi, math.pi),
                                  (0, 0, H), (0, 1), (-1, 1))
        walls.append(m.add_face_from_loop((OrientedEdge(bottom, True), OrientedEdge(L1, True),
                                           OrientedEdge(top, False), OrientedEdge(L0, False)),
                                          (0, 1, 2, 3), surface=surface))
    length = 3 * A
    ring = [m.add_point(-length / 2, offset + R * math.cos(t), R * math.sin(t))
            for t in (.4, .4 + math.pi / 2, .4 + math.pi, .4 + 1.5 * math.pi)]
    pipes = m.extrude([m.add_arc(ring[0], ring[1], ring[2]), m.add_arc(ring[2], ring[3], ring[0])], (length, 0, 0))
    return m, walls, pipes


def imprint(model, wall, pipe, policy):
    result = query_intersection(model, model.handle("face", wall), model.handle("face", pipe))
    return apply_imprint(model, plan_imprint(model, result, policy=policy), policy=policy)


# (A, B, pipe radius / B, pipe offset / B, profile angle): each wall of these four models against the first pipe
FOLD_MODELS = ((10, 6, .25, .9, 1.1), (10, 6, .5, .6, .3), (10, 6, .5, .6, 1.1), (5, 5.0001, .5, .9, 1.1))
FOLD = [(case, wall) for case in FOLD_MODELS for wall in (0, 1)]
STATIONS = np.array(sorted({*np.linspace(0., 1., 65), *(2. ** -k for k in range(7, 60)), *(1 - 2. ** -k for k in range(7, 54))}))


def quadric_curve_edges(model):
    return [edge for edge in model.edges.values() if type(edge.curve) is QuadricIntersectionCurve]


def distances(case, points):
    """Upper bounds of the distances of each point from the ellipse and from the pipe, exact but for the last division."""
    A, B, R, offset = (Fraction(value) for value in (case[0], case[1], case[2] * case[1], case[3] * case[1]))
    found = []
    for x, y, z in ([Fraction(float(value)) for value in point] for point in points):
        # With x**2/A**2 + y**2/B**2 = r**2 the ellipse is |r - 1| |p| / r away along the ray, |p| / r <= max(A, B) and
        # |r - 1| <= |r**2 - 1|. The pipe is |d - R| away, and that is at most |d**2 - R**2| / R.
        wall = abs(x * x / A ** 2 + y * y / B ** 2 - 1)
        pipe = abs((y - offset) ** 2 + z * z - R * R) / R
        found.append((float(wall * max(A, B)), float(pipe)))
    return np.array(found)


def computed_points(edge):
    return np.concatenate([edge.curve.evaluate(STATIONS), [edge.curve.evaluate(float(t)) for t in STATIONS]])


def exact_joint(case, wall):
    """The joint of the wall and the first half pipe as sorted ``(sign of z, from, to)``, in the angle ``u`` on the ellipse."""
    A, B, radius, shift, phi = case
    R, offset, start = radius * B, shift * B, phi + wall * math.pi
    cuts = [start, start + math.pi]
    for y in (offset - R, offset + R, offset + R * math.cos(.4), offset - R * math.cos(.4)):
        if abs(y) <= B:                                         # the folds, and the two lines where the half pipe ends
            cuts += [start + (u - start) % (2 * math.pi) for u in (math.asin(y / B), math.pi - math.asin(y / B))]
    cuts, spans = sorted(u for u in cuts if start <= u <= start + math.pi), []
    for side in (-1, 1):
        for low, high in zip(cuts, cuts[1:]):
            y = B * math.sin((low + high) / 2) - offset
            if abs(y) < R and (math.atan2(side * math.sqrt(R * R - y * y), y) - .4) % (2 * math.pi) < math.pi:
                spans.append((side, low, high))
    return merged(spans)


def merged(spans):
    """Spans that meet end to end as one; an overlap fails."""
    found = []
    for side, low, high in sorted(spans):
        if found and found[-1][0] == side and low < found[-1][2] + 1e-11:
            assert abs(low - found[-1][2]) < 1e-11
            found[-1] = (side, found[-1][1], high)
        else:
            found.append((side, low, high))
    return found


@pytest.fixture
def ratio_of_residues(monkeypatch):
    """The evaluator as it was before ``base_fold``: at these folds its points are far off the pipe."""
    monkeypatch.setattr(quadric_curves, "base_fold", lambda fs, anchor: False)
    quadric_curves._cached_bounds.cache_clear()
    yield
    quadric_curves._cached_bounds.cache_clear()


@pytest.mark.parametrize("policy", ("connect", "imprint"))
@pytest.mark.parametrize("case, wall", FOLD)
def test_a_fold_on_the_profile_is_imprinted_on_both_surfaces(case, wall, policy):
    """Refused before: the points, the boxes, the joint and the areas of the pieces, without the library's formulas."""
    A, B, radius, shift, phi = case
    R, offset = radius * B, shift * B
    model, walls, pipes = wall_and_pipe(*case)
    kept = {*walls, *pipes} - {walls[wall], pipes[0]}
    imprint(model, walls[wall], pipes[0], policy)
    edges = quadric_curve_edges(model)
    assert len(edges) == (5, 3)[wall]
    for edge in edges:
        ends = np.array([model.vertex_position(vertex) for vertex in (edge.start, edge.end)])
        points = np.concatenate([computed_points(edge), model.sample_edge(edge.id, STATIONS), ends])
        assert distances(case, points).max() < 1e-13
        assert np.abs(points[[0, len(STATIONS) - 1]] - ends).max() < 1e-13
        lower, upper = edge.curve.bounds()
        assert np.all(lower <= points) and np.all(points <= upper)

    # The areas on the unrolled surfaces: Green's integral of z ds on the wall and of x R dv on the pipe, along the exact
    # curve between the ends of each edge. With t = sin(w)**2 the square root at a fold is smooth.
    nodes, weights = np.polynomial.legendre.leggauss(80)
    w = (nodes + 1) * math.pi / 4
    share, weight = np.sin(w) ** 2, weights * math.pi / 4 * np.sin(2 * w)

    def speed(u):
        return np.hypot(A * np.sin(u), B * np.cos(u))

    def on_wall(points):
        return np.unwrap(np.arctan2(points[:, 1] / B, points[:, 0] / A)), points[:, 2]

    def on_pipe(points):
        return np.unwrap(np.arctan2(points[:, 2], points[:, 1] - offset)), points[:, 0]

    def moment(source, oriented, of_wall):
        edge, sign = source.edges[oriented.edge], 1 if oriented.forward else -1
        points = source.sample_edge(edge.id, np.linspace(0., 1., 33))
        angle, height = (on_wall if of_wall else on_pipe)(points)
        steps, total = np.diff(angle), angle[-1] - angle[0]
        if abs(total) < 1e-12:
            return 0.
        assert np.all(steps * total > 0)                                            # no piece runs back on itself
        at = angle[0] + total * share
        if type(edge.curve) is not QuadricIntersectionCurve:
            value = np.full_like(at, height[16])
        elif of_wall:
            value = np.sign(height[16]) * np.sqrt(np.maximum(R ** 2 - (B * np.sin(at) - offset) ** 2, 0.))
        else:
            value = np.sign(height[16]) * A * np.sqrt(np.maximum(1 - ((offset + R * np.cos(at)) / B) ** 2, 0.))
        return sign * total * float(np.sum(weight * value * (speed(at) if of_wall else R)))

    def on_outline(edge, of_wall):
        angle, height = (on_wall if of_wall else on_pipe)(model.sample_edge(edge.id, np.linspace(0., 1., 9)))
        angle = (angle - (phi + wall * math.pi if of_wall else .4)) % (2 * math.pi)
        side = [np.abs(np.abs(height) - (3 * R if of_wall else 1.5 * A)), np.minimum(angle, 2 * math.pi - angle), np.abs(angle - math.pi)]
        return min(distance.max() for distance in side) < 1e-12

    # The joint is complete, without overlap: its edges together are the exact spans of the ellipse.
    joint = []
    for edge in edges:
        angle, height = on_wall(model.sample_edge(edge.id, np.linspace(0., 1., 33)))
        start = phi + wall * math.pi
        angle += 2 * math.pi * round((start + math.pi / 2 - angle[16]) / (2 * math.pi))
        joint.append((int(np.sign(height[16])), min(angle[0], angle[-1]), max(angle[0], angle[-1])))
    joint, exact = merged(joint), exact_joint(case, wall)
    assert [span[0] for span in joint] == [span[0] for span in exact]
    assert np.abs(np.array(joint) - np.array(exact)).max() < 1e-11

    areas, users = {True: [], False: []}, {}
    untouched, *faces = wall_and_pipe(*case)
    stored, own = ({face['id']: face['surface'] for face in to_dict(source)['faces']} for source in (model, untouched))
    before = {True: untouched.faces[faces[0][wall]], False: untouched.faces[faces[1][0]]}
    for face in model.faces.values():
        if face.id in kept:
            continue
        of_wall = type(face.surface) is ExtrudedSurface and type(face.surface.directrix) is EllipseDirectrix
        assert face.parameterization is before[of_wall].parameterization is None    # the surface alone gives the normal
        support = own[before[of_wall].id]                       # the same surface; a piece of a pipe may be a shorter arc
        assert {key for key in support if stored[face.id][key] != support[key]} <= {"sweep_angle"}
        if not of_wall:                                        # and not turned the other way: that would turn the normal
            assert 0 < stored[face.id]["sweep_angle"] / support["sweep_angle"] <= 1
        area = 0.
        for oriented in [oriented for loop in (face.loop, *face.holes) for oriented in loop]:
            border = model.sample_edge(oriented.edge, np.linspace(0., 1., 33))
            assert distances(case, border)[:, 0 if of_wall else 1].max() < 1e-13
            area += moment(model, oriented, of_wall)
            users.setdefault((oriented.edge, of_wall), []).append((face.id, oriented.forward))
        areas[of_wall].append(area)
    # The borders of the pieces cancel but for the outline of the face, so with one orientation they cover it once.
    for (edge, of_wall), uses in users.items():
        assert len({face for face, _ in uses}) == len(uses)
        if len(uses) == 1:
            assert on_outline(model.edges[edge], of_wall)
        else:
            assert sorted(forward for _, forward in uses) == [False, True]
    assert all(len(users[edge.id, of_wall]) == 2 for edge in edges for of_wall in (True, False))    # the shared joint
    # The other wall and the other half pipe are still there and whole; only their borders have more edges.
    assert kept < set(model.faces) and len(kept) == 2
    for identifier in kept:
        of_wall, old = identifier in walls, untouched.faces[identifier]
        assert stored[identifier] == own[identifier]
        assert (sum(moment(model, oriented, of_wall) for oriented in model.faces[identifier].loop)
                == pytest.approx(sum(moment(untouched, oriented, of_wall) for oriented in old.loop), rel=1e-12))
        assert not model.faces[identifier].holes
    # The faces are still sewn together: an edge with one face lies on a free rim, the ends of the wall or of the pipe.
    # Nothing loose is added: every edge borders a face, and every new point ends an edge or is the via point of an arc.
    faces_of = {edge: [] for edge in model.edges}
    for face in model.faces.values():
        for oriented in [oriented for loop in (face.loop, *face.holes) for oriented in loop]:
            faces_of[oriented.edge].append(type(face.surface) is ExtrudedSurface)
    assert all(faces_of.values())
    for edge, of in faces_of.items():
        if len(of) == 1:
            along = model.sample_edge(edge, np.linspace(0., 1., 9))[:, 2 if of[0] else 0]
            assert np.ptp(along) < 1e-12 and abs(abs(along[0]) - (3 * R if of[0] else 1.5 * A)) < 1e-12
    used = {vertex for edge in model.edges.values()
            for vertex in (edge.start, edge.end, *([edge.curve.via_vertex] if type(edge.curve) is Arc else []))}
    assert used <= set(model.vertices) and set(model.vertices) - used <= set(untouched.vertices)
    whole = phi + wall * math.pi + math.pi * share
    expected = {True: 6 * R * math.pi * float(np.sum(weight * speed(whole))), False: math.pi * R * 3 * A}
    for of_wall, found in areas.items():
        whole = sum(moment(untouched, oriented, of_wall) for oriented in before[of_wall].loop)
        assert abs(whole) == pytest.approx(expected[of_wall], rel=1e-12)
        assert min(math.copysign(1., whole) * area for area in found) > .1
        assert sum(found) == pytest.approx(whole, rel=1e-12)


@pytest.mark.parametrize("policy", ("connect", "imprint"))
@pytest.mark.parametrize("case, wall", FOLD)
def test_edge_points_off_a_support_refuse_the_imprint(case, wall, policy, ratio_of_residues, monkeypatch):
    with monkeypatch.context() as patch:                                            # the refused edges really are off
        patch.setattr(batch_intersections, "require_new_edges_on_supports", lambda model, before, check: None)
        model, walls, pipes = wall_and_pipe(*case)
        imprint(model, walls[wall], pipes[0], policy)
        points = np.concatenate([computed_points(edge) for edge in quadric_curve_edges(model)])
        assert np.abs(np.hypot(points[:, 1] - case[3] * case[1], points[:, 2]) - case[2] * case[1]).max() > 40
    model, walls, pipes = wall_and_pipe(*case)
    before, revision = to_dict(model), model.revision
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        imprint(model, walls[wall], pipes[0], policy)
    assert model.revision == revision
    assert to_dict(model) == before


def test_refusal_rolls_back_inside_a_caller_transaction(ratio_of_residues):
    model, walls, pipes = wall_and_pipe(*FOLD_MODELS[1])
    before = to_dict(model)
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        with model.transaction():
            imprint(model, walls[0], pipes[0], "connect")
    assert to_dict(model) == before


@pytest.mark.parametrize("policy", ("connect", "imprint"))
def test_an_imprint_with_near_points_is_applied(policy):
    model, walls, pipes = wall_and_pipe(10, 6, .5, .3, .3)
    imprint(model, walls[0], pipes[0], policy)
    edges = [e for e in model.edges.values() if type(e.curve) is QuadricIntersectionCurve]
    assert edges
    assert all(np.isfinite(model.sample_edge(e.id, np.linspace(0, 1, 9))).all() for e in edges)


def apply_with_budget(budget, callback=None):
    """The good model, planned freely and applied with the given predicate budget."""
    model, walls, pipes = wall_and_pipe(10, 6, .5, .3, .3)
    operands = (model.handle("face", walls[0]), model.handle("face", pipes[0]))
    plan = batch_intersections.plan_intersections(model, operands, policy=IntersectionBatchPolicy())
    batch_intersections.apply_intersections(
        model, plan, policy=IntersectionBatchPolicy(max_predicates=budget, cancellation_check=callback))
    return model


def fits(budget):
    try:
        apply_with_budget(budget)
    except GeometryError as error:
        assert "budget exhausted" in str(error)
        return False
    return True


def test_the_check_spends_none_of_the_predicate_budget(monkeypatch):
    check = batch_intersections.require_new_edges_on_supports
    monkeypatch.setattr(batch_intersections, "require_new_edges_on_supports", lambda model, before, check: None)
    low, high = 0, 1
    while not fits(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        low, high = (low, middle) if fits(middle) else (middle, high)
    monkeypatch.setattr(batch_intersections, "require_new_edges_on_supports", check)
    assert fits(high)


def test_the_check_honours_cancellation(monkeypatch):
    check, entered = batch_intersections.require_new_edges_on_supports, []

    def wrapped(model, before, cancelled):
        entered.append(True)
        check(model, before, cancelled)

    monkeypatch.setattr(batch_intersections, "require_new_edges_on_supports", wrapped)
    with pytest.raises(GeometryError, match="application cancelled"):
        apply_with_budget(None, callback=lambda: bool(entered))
    assert entered


class Stored:
    """A curve record that computes the given points: ``array`` on the array path, ``scalar`` one at a time."""

    transform = IDENTITY

    def __init__(self, first, second, array, scalar=None):
        self.first, self.second = SimpleNamespace(quadric=lambda: first), second
        self.array, self.scalar = array, array if scalar is None else scalar

    def evaluate(self, parameters):
        if np.ndim(parameters):
            return np.array([self.array] * len(parameters), dtype=float)
        return np.array(self.scalar, dtype=float)


def refused(curve, ends=((1., 0., 0.), (0., 1., 0.)), tolerance=None):
    if tolerance is None:
        model = GeometryModel()
        edge = model.add_line(model.add_point(*ends[0]), model.add_point(*ends[1]))
    else:                                                       # a stored tolerance alone
        edge = 1
        model = SimpleNamespace(edges={edge: SimpleNamespace(start=0, end=1)}, vertex_position=ends.__getitem__,
                                tolerance=SimpleNamespace(effective_surface_residual=lambda size: tolerance))
    try:
        _imprint_surface_check._require_on_supports(model, edge, curve)
    except GeometryError as error:
        assert "do not lie on both support surfaces" in str(error)
        return True
    return False


def plane(normal, origin=(0., 0., 0.)):
    return QuadricSupport("plane", origin, normal)


def general(matrix, linear=(0., 0., 0.), constant=0.):
    return QuadricSupport("general", matrix=matrix, linear=linear, constant=constant)


PIPE, FLOOR = QuadricSupport("cylinder", (0., 0., 0.), (0., 0., 1.), 1.), plane((0., 0., 1.))
ON, OFF_PIPE, OFF_FLOOR = (1., 0., 0.), (2., 0., 0.), (1., 0., 1.)


def test_each_support_and_each_evaluation_path_is_checked():
    assert not refused(Stored(PIPE, FLOOR, ON))
    assert refused(Stored(PIPE, FLOOR, OFF_PIPE))
    assert refused(Stored(PIPE, FLOOR, OFF_FLOOR))
    assert refused(Stored(PIPE, FLOOR, OFF_PIPE, ON))
    assert refused(Stored(PIPE, FLOOR, ON, OFF_PIPE))


# x = 0 and x = 2, with every coefficient the smallest subnormal
TINY = general((5e-324, 0, 0, 0, 0, 0, 0, 0, 0), (-5e-324, 0, 0))
# x = -1 and x = 1, and the two planes x = 0 and y = 0, with coefficients near the largest double
LARGE = general((1e200, 0, 0, 0, 0, 0, 0, 0, 0), constant=-1e200)
HUGE = general((0, 1e308, 0, 1e308, 0, 0, 0, 0, 0))


@pytest.mark.parametrize("support, on, off", [
    (TINY, (0., 0., 0.), (5., 0., 0.)), (TINY, (2., 0., 0.), (-3., 0., 0.)),
    (LARGE, (1., 0., 0.), (0., 0., 0.)), (HUGE, (0., 2., 0.), (1., 2., 0.))])
def test_coefficients_at_the_ends_of_the_double_range(support, on, off):
    assert not refused(Stored(FLOOR, support, on))
    assert refused(Stored(FLOOR, support, off))


def test_coordinates_too_large_to_square():
    big = 2.0 ** 520
    along = QuadricSupport("cylinder", (0., 0., 0.), (1., 0., 0.), 1.)
    ends = ((big, 1., 0.), (big, -1., 0.))
    assert not refused(Stored(along, plane((0., 0., 1.)), (big, 1., 0.)), ends)
    assert refused(Stored(along, plane((0., 0., 1.)), (big, 119., 0.)), ends)
    # computed points so far apart that their distance has no square
    assert not refused(Stored(FLOOR, FLOOR, (big, big, 0.)))


def test_the_largest_tolerance_is_no_overflow():
    assert not refused(Stored(FLOOR, FLOOR, (0., 0., 2.0 ** 1023)), tolerance=sys.float_info.max)


def test_the_floats_about_a_point_are_not_lost_in_the_tolerance():
    # the plane x = 1 + 2**-1073 is two of the smallest floats beyond the tolerance of the point x = 0
    zero = (Fraction(0),) * 3
    form = ((zero, zero, zero), (Fraction(1, 2), Fraction(0), Fraction(0)), -1 - Fraction(1, 2 ** 1073))
    beyond = SimpleNamespace(exact_relative=lambda origin: form)
    assert not refused(Stored(FLOOR, beyond, (0., 0., 0.)), tolerance=1.)


def test_a_cone_near_its_apex_is_checked_on_the_frame_its_curve_is_built_on():
    # the stored axis has not exactly unit length; the apex is the origin and the ring is far from it
    radius = 2.0 ** 20
    ruled = RuledSupport((0.6 * radius, 0.8 * radius, 0.), (0.6, 0.8, 0.), (0., 0., 1.), radius, 1.)
    curve = QuadricIntersectionCurve(ruled, QuadricSupport("plane", (0.009375, 0., 0.), (1., 0., 0.)), -.5, 1.)
    model = GeometryModel()
    edge = model.add_curve(model.add_point(*curve.evaluate(0.)), model.add_point(*curve.evaluate(1.)), curve)
    require_new_edges_on_supports(model, {}, lambda: None)
    assert edge in quadric_edges(model)


def curve_off_its_plane():
    """A joint at a height of 2**55 carried back to the origin: its points are off by the rounding up there."""
    height = 2.0 ** 55
    ruled = RuledSupport((0, 0, height), (0, 0, 1), (1, 0, 0), 1.)
    curve = QuadricIntersectionCurve(ruled, QuadricSupport("plane", (0, 0, height)), 0, math.pi / 2)
    return curve.transformed(((1, 0, 1, -height), (0, 1, 0, 0), (0, 0, 1, -height), (0, 0, 0, 1)))


def test_a_transformed_curve_is_checked_as_it_evaluates():
    moved = curve_off_its_plane()
    model = GeometryModel()
    edge = model.add_curve(model.add_point(*moved.evaluate(0.)), model.add_point(*moved.evaluate(1.)), moved)
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        require_new_edges_on_supports(model, {}, lambda: None)
    assert edge in quadric_edges(model)


def test_an_edge_with_other_end_points_is_checked_again(monkeypatch, ratio_of_residues):
    monkeypatch.setattr(batch_intersections, "require_new_edges_on_supports", lambda model, before, check: None)
    model, walls, pipes = wall_and_pipe(*FOLD_MODELS[1])
    imprint(model, walls[0], pipes[0], "connect")
    seen, calls = quadric_edges(model), []
    require_new_edges_on_supports(model, seen, lambda: calls.append(1))
    assert calls == []
    moved = 0
    for identifier in seen:
        edge = model._edges[identifier]
        model._edges[identifier] = replace(edge, start=edge.end, end=edge.start)
        moved += 1
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        require_new_edges_on_supports(model, seen, lambda: calls.append(1))
    assert moved and calls


def test_a_curve_that_is_off_is_checked_again_with_other_end_points():
    """The same without the old formula."""
    curve, model = curve_off_its_plane(), GeometryModel()
    identifier = model.add_curve(model.add_point(*curve.evaluate(0.)), model.add_point(*curve.evaluate(1.)), curve)
    seen = quadric_edges(model)
    require_new_edges_on_supports(model, seen, lambda: pytest.fail("an edge already seen is not checked again"))
    edge = model._edges[identifier]
    model._edges[identifier] = replace(edge, start=edge.end, end=edge.start)
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        require_new_edges_on_supports(model, seen, lambda: None)


def test_every_checked_edge_polls_for_cancellation():
    model, walls, pipes = wall_and_pipe(10, 6, .5, .3, .3)
    imprint(model, walls[0], pipes[0], "connect")
    calls = []
    require_new_edges_on_supports(model, {}, lambda: calls.append(1))
    assert len(calls) == len(quadric_edges(model)) > 1


def test_reuse_existing_keeps_its_own_refusal():
    model, walls, pipes = wall_and_pipe(*FOLD_MODELS[1])
    operands = (model.handle("face", walls[0]), model.handle("face", pipes[0]))
    policy = IntersectionBatchPolicy(intent=ConnectionIntent.REUSE_EXISTING)
    plan = batch_intersections.plan_intersections(model, operands, policy=policy)
    before = to_dict(model)
    with pytest.raises(GeometryError, match="REUSE_EXISTING requires compatible existing topology"):
        batch_intersections.apply_intersections(model, plan, policy=policy)
    assert to_dict(model) == before
