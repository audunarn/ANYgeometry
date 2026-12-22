"""An imprint whose quadric edge computes points off its two supports is refused (owner decision 220).

The models are an elliptic wall (two half profiles) crossed by a pipe whose axis lies in the profile's mid plane.
Next to a fold the curve evaluator loses precision, and main applied these imprints with edge points up to 134
units away from the pipe, or not finite.
"""
import math

import numpy as np
import pytest

from anygeometry import (GeometryError, GeometryModel, apply_imprint, batch_intersections, plan_imprint,
                         query_intersection)
from anygeometry.batch_intersections import IntersectionBatchPolicy
from anygeometry.exact_curves import EllipticArc
from anygeometry.extrusions import EllipseDirectrix
from anygeometry.model import OrientedEdge
from anygeometry.quadric_curves import QuadricIntersectionCurve
from anygeometry.serialization import to_dict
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
