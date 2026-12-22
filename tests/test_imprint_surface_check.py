"""An imprint whose quadric edge computes points off its two supports is refused (owner decision 220).

The models are an elliptic wall (two half profiles) crossed by a pipe whose axis lies in the profile's mid plane.
Next to a fold the curve evaluator loses precision, and main applied these imprints with edge points up to 134
units away from the pipe, or not finite.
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
from anygeometry import _imprint_surface_check
from anygeometry._imprint_surface_check import quadric_edges, require_new_edges_on_supports
from anygeometry.batch_intersections import IntersectionBatchPolicy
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
BAD_MODELS = ((10, 6, .25, .9, 1.1), (10, 6, .5, .6, .3), (10, 6, .5, .6, 1.1), (5, 5.0001, .5, .9, 1.1))
BAD = [(case, wall) for case in BAD_MODELS for wall in (0, 1)]


@pytest.mark.parametrize("policy", ("connect", "imprint"))
@pytest.mark.parametrize("case, wall", BAD)
def test_edge_points_off_a_support_refuse_the_imprint(case, wall, policy):
    model, walls, pipes = wall_and_pipe(*case)
    before, revision = to_dict(model), model.revision
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        imprint(model, walls[wall], pipes[0], policy)
    assert model.revision == revision
    assert to_dict(model) == before


def test_refusal_rolls_back_inside_a_caller_transaction():
    model, walls, pipes = wall_and_pipe(*BAD_MODELS[1])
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


def test_a_transformed_curve_is_checked_as_it_evaluates():
    height = 2.0 ** 55
    ruled = RuledSupport((0, 0, height), (0, 0, 1), (1, 0, 0), 1.)
    curve = QuadricIntersectionCurve(ruled, QuadricSupport("plane", (0, 0, height)), 0, math.pi / 2)
    moved = curve.transformed(((1, 0, 1, -height), (0, 1, 0, 0), (0, 0, 1, -height), (0, 0, 0, 1)))
    model = GeometryModel()
    edge = model.add_curve(model.add_point(*moved.evaluate(0.)), model.add_point(*moved.evaluate(1.)), moved)
    with pytest.raises(GeometryError, match="do not lie on both support surfaces"):
        require_new_edges_on_supports(model, {}, lambda: None)
    assert edge in quadric_edges(model)


def test_an_edge_with_other_end_points_is_checked_again(monkeypatch):
    monkeypatch.setattr(batch_intersections, "require_new_edges_on_supports", lambda model, before, check: None)
    model, walls, pipes = wall_and_pipe(*BAD_MODELS[1])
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


def test_every_checked_edge_polls_for_cancellation():
    model, walls, pipes = wall_and_pipe(10, 6, .5, .3, .3)
    imprint(model, walls[0], pipes[0], "connect")
    calls = []
    require_new_edges_on_supports(model, {}, lambda: calls.append(1))
    assert len(calls) == len(quadric_edges(model)) > 1


def test_reuse_existing_keeps_its_own_refusal():
    model, walls, pipes = wall_and_pipe(*BAD_MODELS[1])
    operands = (model.handle("face", walls[0]), model.handle("face", pipes[0]))
    policy = IntersectionBatchPolicy(intent=ConnectionIntent.REUSE_EXISTING)
    plan = batch_intersections.plan_intersections(model, operands, policy=policy)
    before = to_dict(model)
    with pytest.raises(GeometryError, match="REUSE_EXISTING requires compatible existing topology"):
        batch_intersections.apply_intersections(model, plan, policy=policy)
    assert to_dict(model) == before
